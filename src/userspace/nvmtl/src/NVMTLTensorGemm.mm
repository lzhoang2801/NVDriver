//
// NVMTLTensorGemm.mm
// NVMTLDriver
//
// Tensor Core (HMMA.16816) acceleration for Apple MPSMatrixMultiplication.
// Hooks MPSMatrixMultiplication dynamically via Objective-C runtime (zero link-time
// dependency on MetalPerformanceShaders.framework) and dispatches high-throughput
// ping-pong / Dual-Half FP32 simdgroup_matrix kernels through the public MTLCommandBuffer
// encoder path (fully compatible with MTL_DEBUG_LAYER and MTL_SHADER_VALIDATION).
//

#import "nvmtl_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach-o/dyld.h>
#include <mutex>
#include <objc/message.h>
#include <objc/runtime.h>
#include <simd/simd.h>

namespace {

static constexpr uint32_t kMPSDataTypeFloat32 = 0x10000020u;
static constexpr uint32_t kMPSDataTypeFloat16 = 0x10000010u;
static constexpr uint64_t kMinTensorGemmWork = 262144ull; // 64*64*64

struct NVMTLGemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint32_t strideA;
    uint32_t strideB;
    uint32_t strideC;
    float alpha;
    float beta;
    uint32_t flags; // bit0: transA, bit1: transB, bit2: aAligned16, bit3: bAligned16
    uint32_t elemOffA;
    uint32_t elemOffB;
    uint32_t elemOffC;
    uint32_t groupW;
};

enum NVMTLGemmKernelId : int {
    kGemmF16F32_128x128_NN = 0,
    kGemmF16F32_128x128_NT = 1,
    kGemmF16F16_128x128_NN = 2,
    kGemmF16F32_128x64_Gen = 3,
    kGemmF16ToF32_128x64_Gen = 4,
    kGemmF32Dual_64x64_NN = 5,
    kGemmF32Dual_64x64_NT = 6,
    kGemmF32Dual_64x64_Gen = 7,
    kGemmF32Fast_128x64_NN = 8,
    kGemmF32Fast_128x64_Gen = 9,
    kGemmNumKernels = 10,
};

enum NVMTLGemmFp32Mode : int {
    kFp32ModeOff = 0,
    kFp32ModeDual = 1,
    kFp32ModeTf32 = 2,
};

static bool envGemmEnabled() {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("NVMTL_NVGEMM");
        cached = (e && e[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static NVMTLGemmFp32Mode envFp32Mode() {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("NVMTL_NVGEMM_FP32");
        if (!e || !*e || strcmp(e, "dual") == 0 || strcmp(e, "1") == 0) {
            cached = kFp32ModeDual;
        } else if (strcmp(e, "tf32") == 0 || strcmp(e, "fast") == 0 || strcmp(e, "2") == 0) {
            cached = kFp32ModeTf32;
        } else if (strcmp(e, "0") == 0 || strcmp(e, "off") == 0) {
            cached = kFp32ModeOff;
        } else {
            cached = kFp32ModeDual;
        }
    }
    return static_cast<NVMTLGemmFp32Mode>(cached);
}

static bool envF16AccEnabled() {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("NVMTL_NVGEMM_F16ACC");
        cached = (e && e[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

static bool envGemmLogEnabled() {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("NVMTL_NVGEMM_LOG");
        cached = (e && e[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

static id _Nullable nvmtlUnwrapProxy(__unsafe_unretained id _Nullable obj) {
    static SEL sBaseSel = sel_registerName("baseObject");
    for (int depth = 0; obj && depth < 8 && [obj respondsToSelector:sBaseSel]; ++depth) {
        __unsafe_unretained id inner = reinterpret_cast<id (*)(__unsafe_unretained id, SEL)>(objc_msgSend)(obj, sBaseSel);
        if (!inner || inner == obj) {
            break;
        }
        obj = inner;
    }
    return obj;
}

static BOOL deviceSupportsMma(NVMTLDevice *dev) {
    if (!dev) {
        return NO;
    }
    SEL sel = @selector(supportsSIMDGroupMatrix);
    if ([dev respondsToSelector:sel]) {
        return reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(dev, sel);
    }
    return NO;
}

static NSString *const kTensorGemmMslSource = @R"METAL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint lda;
    uint ldb;
    uint ldc;
    uint strideA;
    uint strideB;
    uint strideC;
    float alpha;
    float beta;
    uint flags; // bit0: transA, bit1: transB, bit2: aAligned16, bit3: bAligned16
    uint elemOffA;
    uint elemOffB;
    uint elemOffC;
    uint groupW;
};

#define SWIZZLE_TILE(BM, BN, bm, bn) \
    const uint tilesM = (p.M + (BM - 1u)) / BM; \
    const uint tilesN = (p.N + (BN - 1u)) / BN; \
    const uint groupW = (p.groupW != 0u) ? p.groupW : 8u; \
    const uint linear = tgid.y * tilesN + tgid.x; \
    const uint groupSize = tilesM * groupW; \
    const uint groupIdx = linear / groupSize; \
    const uint firstN = groupIdx * groupW; \
    const uint curW = min(groupW, tilesN - firstN); \
    const uint inGroup = linear - groupIdx * groupSize; \
    const uint bm = (inGroup / curW) * BM; \
    const uint bn = (firstN + (inGroup % curW)) * BN; \
    if (bm >= p.M || bn >= p.N) return;

#define LOAD_A_128x32_FAST(dstAs, k0) \
    do { \
        *(threadgroup uint4 *)((dstAs) + aRow0 * SA + aCol) = \
            *(device const uint4 *)(Ab + (bm + aRow0) * p.lda + ((k0) + aCol)); \
        *(threadgroup uint4 *)((dstAs) + (aRow0 + 64u) * SA + aCol) = \
            *(device const uint4 *)(Ab + (bm + aRow0 + 64u) * p.lda + ((k0) + aCol)); \
    } while (0)

#define LOAD_B_32x128_FAST(dstBs, k0) \
    do { \
        *(threadgroup uint4 *)((dstBs) + bRow0 * SB + bCol) = \
            *(device const uint4 *)(Bb + ((k0) + bRow0) * p.ldb + (bn + bCol)); \
        *(threadgroup uint4 *)((dstBs) + (bRow0 + 16u) * SB + bCol) = \
            *(device const uint4 *)(Bb + ((k0) + bRow0 + 16u) * p.ldb + (bn + bCol)); \
    } while (0)

#define LOAD_B_128x32_NT_FAST(dstBs, k0) \
    do { \
        *(threadgroup uint4 *)((dstBs) + aRow0 * SB + aCol) = \
            *(device const uint4 *)(Bb + (bn + aRow0) * p.ldb + ((k0) + aCol)); \
        *(threadgroup uint4 *)((dstBs) + (aRow0 + 64u) * SB + aCol) = \
            *(device const uint4 *)(Bb + (bn + aRow0 + 64u) * p.ldb + ((k0) + aCol)); \
    } while (0)

#define COMPUTE_128x128_NN(srcAs, srcBs) \
    do { \
        _Pragma("unroll") \
        for (uint kk = 0u; kk < 32u; kk += 16u) { \
            simdgroup_half8x8 A0[8], A1[8]; \
            _Pragma("unroll") \
            for (uint i = 0; i < 8; ++i) { \
                simdgroup_load(A0[i], (srcAs) + (wm + i * 8u) * SA + kk, SA); \
                simdgroup_load(A1[i], (srcAs) + (wm + i * 8u) * SA + kk + 8u, SA); \
            } \
            _Pragma("unroll") \
            for (uint j = 0; j < 4; ++j) { \
                simdgroup_half8x8 B0, B1; \
                simdgroup_load(B0, (srcBs) + kk * SB + (wn + j * 8u), SB); \
                simdgroup_load(B1, (srcBs) + (kk + 8u) * SB + (wn + j * 8u), SB); \
                _Pragma("unroll") \
                for (uint i = 0; i < 8; i += 2) { \
                    simdgroup_multiply_accumulate(Cacc[i][j],     A0[i],     B0, Cacc[i][j]); \
                    simdgroup_multiply_accumulate(Cacc[i + 1][j], A0[i + 1], B0, Cacc[i + 1][j]); \
                    simdgroup_multiply_accumulate(Cacc[i][j],     A1[i],     B1, Cacc[i][j]); \
                    simdgroup_multiply_accumulate(Cacc[i + 1][j], A1[i + 1], B1, Cacc[i + 1][j]); \
                } \
            } \
        } \
    } while (0)

#define COMPUTE_128x128_NT(srcAs, srcBs) \
    do { \
        _Pragma("unroll") \
        for (uint kk = 0u; kk < 32u; kk += 16u) { \
            simdgroup_half8x8 A0[8], A1[8]; \
            _Pragma("unroll") \
            for (uint i = 0; i < 8; ++i) { \
                simdgroup_load(A0[i], (srcAs) + (wm + i * 8u) * SA + kk, SA); \
                simdgroup_load(A1[i], (srcAs) + (wm + i * 8u) * SA + kk + 8u, SA); \
            } \
            _Pragma("unroll") \
            for (uint j = 0; j < 4; ++j) { \
                simdgroup_half8x8 B0, B1; \
                simdgroup_load(B0, (srcBs) + (wn + j * 8u) * SB + kk, SB, ulong2(0), true); \
                simdgroup_load(B1, (srcBs) + (wn + j * 8u) * SB + kk + 8u, SB, ulong2(0), true); \
                _Pragma("unroll") \
                for (uint i = 0; i < 8; i += 2) { \
                    simdgroup_multiply_accumulate(Cacc[i][j],     A0[i],     B0, Cacc[i][j]); \
                    simdgroup_multiply_accumulate(Cacc[i + 1][j], A0[i + 1], B0, Cacc[i + 1][j]); \
                    simdgroup_multiply_accumulate(Cacc[i][j],     A1[i],     B1, Cacc[i][j]); \
                    simdgroup_multiply_accumulate(Cacc[i + 1][j], A1[i + 1], B1, Cacc[i + 1][j]); \
                } \
            } \
        } \
    } while (0)

#define COMPUTE_128x64_NN(srcAs, srcBs) \
    do { \
        _Pragma("unroll") \
        for (uint kk = 0u; kk < 32u; kk += 16u) { \
            simdgroup_half8x8 A0[4], A1[4]; \
            _Pragma("unroll") \
            for (uint i = 0; i < 4; ++i) { \
                simdgroup_load(A0[i], (srcAs) + (wm + i * 8u) * SA + kk, SA); \
                simdgroup_load(A1[i], (srcAs) + (wm + i * 8u) * SA + kk + 8u, SA); \
            } \
            _Pragma("unroll") \
            for (uint j = 0; j < 4; ++j) { \
                simdgroup_half8x8 B0, B1; \
                simdgroup_load(B0, (srcBs) + kk * SB + (wn + j * 8u), SB); \
                simdgroup_load(B1, (srcBs) + (kk + 8u) * SB + (wn + j * 8u), SB); \
                _Pragma("unroll") \
                for (uint i = 0; i < 4; i += 2) { \
                    simdgroup_multiply_accumulate(Cacc[i][j],     A0[i],     B0, Cacc[i][j]); \
                    simdgroup_multiply_accumulate(Cacc[i + 1][j], A0[i + 1], B0, Cacc[i + 1][j]); \
                    simdgroup_multiply_accumulate(Cacc[i][j],     A1[i],     B1, Cacc[i][j]); \
                    simdgroup_multiply_accumulate(Cacc[i + 1][j], A1[i + 1], B1, Cacc[i + 1][j]); \
                } \
            } \
        } \
    } while (0)

// Exact 10-bit normal split immune to Metal -ffast-math folding `fv - float4(half4(fv)) -> 0`.
// For FP16 subnormals (|fv| < 2^-14), round to nearest 2^-24 via rint so hi remains non-zero down to 6e-8.
inline void split_f32_dual4(float4 fv, thread half4 &hv, thread half4 &lv) {
    float4 norm_hi = as_type<float4>((as_type<uint4>(fv) + 0x00001000u) & 0xFFFFE000u);
    float4 sub_hi = rint(fv * 16777216.0f) * 5.9604644775390625e-8f;
    float4 hi_f = select(sub_hi, norm_hi, abs(fv) >= float4(6.103515625e-5f));
    hv = half4(hi_f);
    lv = half4((fv - hi_f) * 2048.0f);
}

inline void split_f32_dual1(float fv, thread half &hv, thread half &lv) {
    float hi_f = (fabs(fv) >= 6.103515625e-5f)
                     ? as_type<float>((as_type<uint>(fv) + 0x00001000u) & 0xFFFFE000u)
                     : (rint(fv * 16777216.0f) * 5.9604644775390625e-8f);
    hv = half(hi_f);
    lv = half((fv - hi_f) * 2048.0f);
}

// -----------------------------------------------------------------------------
// 0. Fast aligned NN 128x128x32 FP16->F32acc (Static Ping-Pong, ~13-20 TFLOPS)
// -----------------------------------------------------------------------------
kernel void nvgemm_f16_f32_128x128_nn_pp(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device half *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    SWIZZLE_TILE(128u, 128u, bm, bn);
    const uint batch = tgid.z;
    device const half *Ab = A + batch * p.strideA;
    device const half *Bb = B + batch * p.strideB;
    device half *Cb = C + batch * p.strideC;

    constexpr uint SA = 40u;
    constexpr uint SB = 136u;
    threadgroup half As0[128u * SA];
    threadgroup half As1[128u * SA];
    threadgroup half Bs0[32u * SB];
    threadgroup half Bs1[32u * SB];

    const uint wm = (simd_id >> 2) * 64u;
    const uint wn = (simd_id & 3u) * 32u;

    simdgroup_float8x8 Cacc[8][4];
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            Cacc[i][j] = simdgroup_float8x8(0.0f);

    const uint aRow0 = tid >> 2;
    const uint aCol = (tid & 3u) << 3;
    const uint bRow0 = tid >> 4;
    const uint bCol = (tid & 15u) << 3;

    LOAD_A_128x32_FAST(As0, 0u);
    LOAD_B_32x128_FAST(Bs0, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= p.K; k0 += 64u) {
        uint4 a0 = *(device const uint4 *)(Ab + (bm + aRow0) * p.lda + (k0 + 32u + aCol));
        uint4 a1 = *(device const uint4 *)(Ab + (bm + aRow0 + 64u) * p.lda + (k0 + 32u + aCol));
        uint4 b0 = *(device const uint4 *)(Bb + (k0 + 32u + bRow0) * p.ldb + (bn + bCol));
        uint4 b1 = *(device const uint4 *)(Bb + (k0 + 32u + bRow0 + 16u) * p.ldb + (bn + bCol));

        COMPUTE_128x128_NN(As0, Bs0);

        *(threadgroup uint4 *)(As1 + aRow0 * SA + aCol) = a0;
        *(threadgroup uint4 *)(As1 + (aRow0 + 64u) * SA + aCol) = a1;
        *(threadgroup uint4 *)(Bs1 + bRow0 * SB + bCol) = b0;
        *(threadgroup uint4 *)(Bs1 + (bRow0 + 16u) * SB + bCol) = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool hasMore = (k0 + 64u < p.K);
        if (hasMore) {
            a0 = *(device const uint4 *)(Ab + (bm + aRow0) * p.lda + (k0 + 64u + aCol));
            a1 = *(device const uint4 *)(Ab + (bm + aRow0 + 64u) * p.lda + (k0 + 64u + aCol));
            b0 = *(device const uint4 *)(Bb + (k0 + 64u + bRow0) * p.ldb + (bn + bCol));
            b1 = *(device const uint4 *)(Bb + (k0 + 64u + bRow0 + 16u) * p.ldb + (bn + bCol));
        }

        COMPUTE_128x128_NN(As1, Bs1);

        if (hasMore) {
            *(threadgroup uint4 *)(As0 + aRow0 * SA + aCol) = a0;
            *(threadgroup uint4 *)(As0 + (aRow0 + 64u) * SA + aCol) = a1;
            *(threadgroup uint4 *)(Bs0 + bRow0 * SB + bCol) = b0;
            *(threadgroup uint4 *)(Bs0 + (bRow0 + 16u) * SB + bCol) = b1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < p.K) {
        COMPUTE_128x128_NN(As0, Bs0);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(As0);
    const uint lane = tid & 31u;
    const uint wBase = simd_id * 256u;
    const uint stRow = lane >> 2;
    const uint stCol = (lane & 3u) << 3;
    const bool hasBeta = (p.beta != 0.0f);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_store(Cacc[i][j], Cs + wBase + j * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint gm = bm + wm + i * 8u + stRow;
        const uint gnBase = bn + wn + stCol;
        float4 v0 = *(threadgroup float4 *)(Cs + wBase + stRow * 32u + stCol) * p.alpha;
        float4 v1 = *(threadgroup float4 *)(Cs + wBase + stRow * 32u + stCol + 4u) * p.alpha;
        if (hasBeta) {
            v0 += float4(*(device const half4 *)(Cb + gm * p.ldc + gnBase)) * p.beta;
            v1 += float4(*(device const half4 *)(Cb + gm * p.ldc + gnBase + 4u)) * p.beta;
        }
        *(device half4 *)(Cb + gm * p.ldc + gnBase) = half4(v0);
        *(device half4 *)(Cb + gm * p.ldc + gnBase + 4u) = half4(v1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// 1. Fast aligned NT 128x128x32 FP16->F32acc (Y = X * W^T, hardware LDSM.16.M88!)
// -----------------------------------------------------------------------------
kernel void nvgemm_f16_f32_128x128_nt_pp(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device half *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    SWIZZLE_TILE(128u, 128u, bm, bn);
    const uint batch = tgid.z;
    device const half *Ab = A + batch * p.strideA;
    device const half *Bb = B + batch * p.strideB;
    device half *Cb = C + batch * p.strideC;

    constexpr uint SA = 40u;
    constexpr uint SB = 40u;
    threadgroup half As0[128u * SA];
    threadgroup half As1[128u * SA];
    threadgroup half Bs0[128u * SB];
    threadgroup half Bs1[128u * SB];

    const uint wm = (simd_id >> 2) * 64u;
    const uint wn = (simd_id & 3u) * 32u;

    simdgroup_float8x8 Cacc[8][4];
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            Cacc[i][j] = simdgroup_float8x8(0.0f);

    const uint aRow0 = tid >> 2;
    const uint aCol = (tid & 3u) << 3;

    LOAD_A_128x32_FAST(As0, 0u);
    LOAD_B_128x32_NT_FAST(Bs0, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= p.K; k0 += 64u) {
        uint4 a0 = *(device const uint4 *)(Ab + (bm + aRow0) * p.lda + (k0 + 32u + aCol));
        uint4 a1 = *(device const uint4 *)(Ab + (bm + aRow0 + 64u) * p.lda + (k0 + 32u + aCol));
        uint4 b0 = *(device const uint4 *)(Bb + (bn + aRow0) * p.ldb + (k0 + 32u + aCol));
        uint4 b1 = *(device const uint4 *)(Bb + (bn + aRow0 + 64u) * p.ldb + (k0 + 32u + aCol));

        COMPUTE_128x128_NT(As0, Bs0);

        *(threadgroup uint4 *)(As1 + aRow0 * SA + aCol) = a0;
        *(threadgroup uint4 *)(As1 + (aRow0 + 64u) * SA + aCol) = a1;
        *(threadgroup uint4 *)(Bs1 + aRow0 * SB + aCol) = b0;
        *(threadgroup uint4 *)(Bs1 + (aRow0 + 64u) * SB + aCol) = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool hasMore = (k0 + 64u < p.K);
        if (hasMore) {
            a0 = *(device const uint4 *)(Ab + (bm + aRow0) * p.lda + (k0 + 64u + aCol));
            a1 = *(device const uint4 *)(Ab + (bm + aRow0 + 64u) * p.lda + (k0 + 64u + aCol));
            b0 = *(device const uint4 *)(Bb + (bn + aRow0) * p.ldb + (k0 + 64u + aCol));
            b1 = *(device const uint4 *)(Bb + (bn + aRow0 + 64u) * p.ldb + (k0 + 64u + aCol));
        }

        COMPUTE_128x128_NT(As1, Bs1);

        if (hasMore) {
            *(threadgroup uint4 *)(As0 + aRow0 * SA + aCol) = a0;
            *(threadgroup uint4 *)(As0 + (aRow0 + 64u) * SA + aCol) = a1;
            *(threadgroup uint4 *)(Bs0 + aRow0 * SB + aCol) = b0;
            *(threadgroup uint4 *)(Bs0 + (aRow0 + 64u) * SB + aCol) = b1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < p.K) {
        COMPUTE_128x128_NT(As0, Bs0);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(As0);
    const uint lane = tid & 31u;
    const uint wBase = simd_id * 256u;
    const uint stRow = lane >> 2;
    const uint stCol = (lane & 3u) << 3;
    const bool hasBeta = (p.beta != 0.0f);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_store(Cacc[i][j], Cs + wBase + j * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint gm = bm + wm + i * 8u + stRow;
        const uint gnBase = bn + wn + stCol;
        float4 v0 = *(threadgroup float4 *)(Cs + wBase + stRow * 32u + stCol) * p.alpha;
        float4 v1 = *(threadgroup float4 *)(Cs + wBase + stRow * 32u + stCol + 4u) * p.alpha;
        if (hasBeta) {
            v0 += float4(*(device const half4 *)(Cb + gm * p.ldc + gnBase)) * p.beta;
            v1 += float4(*(device const half4 *)(Cb + gm * p.ldc + gnBase + 4u)) * p.beta;
        }
        *(device half4 *)(Cb + gm * p.ldc + gnBase) = half4(v0);
        *(device half4 *)(Cb + gm * p.ldc + gnBase + 4u) = half4(v1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// 2. Fast aligned NN 128x128x32 FP16->F16acc (Opt-in NVMTL_NVGEMM_F16ACC=1, ~19-30 TFLOPS!)
// -----------------------------------------------------------------------------
kernel void nvgemm_f16_f16_128x128_nn_pp(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device half *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    SWIZZLE_TILE(128u, 128u, bm, bn);
    const uint batch = tgid.z;
    device const half *Ab = A + batch * p.strideA;
    device const half *Bb = B + batch * p.strideB;
    device half *Cb = C + batch * p.strideC;

    constexpr uint SA = 40u;
    constexpr uint SB = 136u;
    threadgroup half As0[128u * SA];
    threadgroup half As1[128u * SA];
    threadgroup half Bs0[32u * SB];
    threadgroup half Bs1[32u * SB];

    const uint wm = (simd_id >> 2) * 64u;
    const uint wn = (simd_id & 3u) * 32u;

    simdgroup_half8x8 Cacc[8][4];
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            Cacc[i][j] = simdgroup_half8x8(0.0h);

    const uint aRow0 = tid >> 2;
    const uint aCol = (tid & 3u) << 3;
    const uint bRow0 = tid >> 4;
    const uint bCol = (tid & 15u) << 3;

    LOAD_A_128x32_FAST(As0, 0u);
    LOAD_B_32x128_FAST(Bs0, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= p.K; k0 += 64u) {
        uint4 a0 = *(device const uint4 *)(Ab + (bm + aRow0) * p.lda + (k0 + 32u + aCol));
        uint4 a1 = *(device const uint4 *)(Ab + (bm + aRow0 + 64u) * p.lda + (k0 + 32u + aCol));
        uint4 b0 = *(device const uint4 *)(Bb + (k0 + 32u + bRow0) * p.ldb + (bn + bCol));
        uint4 b1 = *(device const uint4 *)(Bb + (k0 + 32u + bRow0 + 16u) * p.ldb + (bn + bCol));

        COMPUTE_128x128_NN(As0, Bs0);

        *(threadgroup uint4 *)(As1 + aRow0 * SA + aCol) = a0;
        *(threadgroup uint4 *)(As1 + (aRow0 + 64u) * SA + aCol) = a1;
        *(threadgroup uint4 *)(Bs1 + bRow0 * SB + bCol) = b0;
        *(threadgroup uint4 *)(Bs1 + (bRow0 + 16u) * SB + bCol) = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool hasMore = (k0 + 64u < p.K);
        if (hasMore) {
            a0 = *(device const uint4 *)(Ab + (bm + aRow0) * p.lda + (k0 + 64u + aCol));
            a1 = *(device const uint4 *)(Ab + (bm + aRow0 + 64u) * p.lda + (k0 + 64u + aCol));
            b0 = *(device const uint4 *)(Bb + (k0 + 64u + bRow0) * p.ldb + (bn + bCol));
            b1 = *(device const uint4 *)(Bb + (k0 + 64u + bRow0 + 16u) * p.ldb + (bn + bCol));
        }

        COMPUTE_128x128_NN(As1, Bs1);

        if (hasMore) {
            *(threadgroup uint4 *)(As0 + aRow0 * SA + aCol) = a0;
            *(threadgroup uint4 *)(As0 + (aRow0 + 64u) * SA + aCol) = a1;
            *(threadgroup uint4 *)(Bs0 + bRow0 * SB + bCol) = b0;
            *(threadgroup uint4 *)(Bs0 + (bRow0 + 16u) * SB + bCol) = b1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < p.K) {
        COMPUTE_128x128_NN(As0, Bs0);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half *Cs = As0;
    const uint lane = tid & 31u;
    const uint wBase = simd_id * 256u;
    const uint stRow = lane >> 2;
    const uint stCol = (lane & 3u) << 3;
    const bool simpleStore = (p.alpha == 1.0f && p.beta == 0.0f);
    const bool hasBeta = (p.beta != 0.0f);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_store(Cacc[i][j], Cs + wBase + j * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint gm = bm + wm + i * 8u + stRow;
        const uint gnBase = bn + wn + stCol;
        if (simpleStore) {
            *(device uint4 *)(Cb + gm * p.ldc + gnBase) = *(threadgroup uint4 *)(Cs + wBase + stRow * 32u + stCol);
        } else {
            float4 v0 = float4(*(threadgroup half4 *)(Cs + wBase + stRow * 32u + stCol)) * p.alpha;
            float4 v1 = float4(*(threadgroup half4 *)(Cs + wBase + stRow * 32u + stCol + 4u)) * p.alpha;
            if (hasBeta) {
                v0 += float4(*(device const half4 *)(Cb + gm * p.ldc + gnBase)) * p.beta;
                v1 += float4(*(device const half4 *)(Cb + gm * p.ldc + gnBase + 4u)) * p.beta;
            }
            *(device half4 *)(Cb + gm * p.ldc + gnBase) = half4(v0);
            *(device half4 *)(Cb + gm * p.ldc + gnBase + 4u) = half4(v1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// 3 & 4. General 128x64x32 FP16->F32acc (ALL 4 transpose modes, odd M/N/K, F16 or F32 C)
// -----------------------------------------------------------------------------
template <typename OutT>
inline void nvgemm_f16_gen_impl(
    device const half *A,
    device const half *B,
    device OutT *C,
    constant GemmParams &p,
    threadgroup half *As,
    threadgroup half *Bs,
    uint3 tgid,
    uint tid,
    uint simd_id)
{
    SWIZZLE_TILE(128u, 64u, bm, bn);
    const uint batch = tgid.z;
    device const half *Ab = A + p.elemOffA + batch * p.strideA;
    device const half *Bb = B + p.elemOffB + batch * p.strideB;
    device OutT *Cb = C + p.elemOffC + batch * p.strideC;

    constexpr uint SA = 40u;
    constexpr uint SB = 72u;

    const uint wm = (simd_id >> 1) * 32u;
    const uint wn = (simd_id & 1u) * 32u;

    simdgroup_float8x8 Cacc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            Cacc[i][j] = simdgroup_float8x8(0.0f);

    const bool transA = (p.flags & 1u) != 0u;
    const bool transB = (p.flags & 2u) != 0u;
    const bool aVecOk = (p.flags & 4u) != 0u;
    const bool bVecOk = (p.flags & 8u) != 0u;

    const uint aRow0 = tid >> 2;        // 0..63
    const uint aCol = (tid & 3u) << 3;  // 0, 8, 16, 24
    const uint taRow0 = tid >> 5;       // 0..7
    const uint taCol = (tid & 31u) << 2;// 0..124
    const uint bRow = tid >> 3;         // 0..31
    const uint bCol = (tid & 7u) << 3;  // 0..56
    const uint tbRow = tid >> 2;        // 0..63
    const uint tbCol = (tid & 3u) << 3; // 0, 8, 16, 24

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (!transA) {
            const bool kFull = (k0 + 32u <= p.K) && aVecOk;
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                const uint row = aRow0 + r * 64u;
                const uint gm = bm + row;
                if (gm < p.M) {
                    if (kFull) {
                        *(threadgroup uint4 *)(As + row * SA + aCol) =
                            *(device const uint4 *)(Ab + gm * p.lda + (k0 + aCol));
                    } else {
                        #pragma unroll
                        for (uint e = 0; e < 8; ++e) {
                            const uint gk = k0 + aCol + e;
                            As[row * SA + aCol + e] = (gk < p.K) ? Ab[gm * p.lda + gk] : half(0.0h);
                        }
                    }
                } else {
                    *(threadgroup uint4 *)(As + row * SA + aCol) = uint4(0u);
                }
            }
        } else {
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                const uint kLoc = taRow0 + r * 8u;
                const uint gk = k0 + kLoc;
                #pragma unroll
                for (uint e = 0; e < 4; ++e) {
                    const uint mLoc = taCol + e;
                    const uint gm = bm + mLoc;
                    As[mLoc * SA + kLoc] = (gk < p.K && gm < p.M) ? Ab[gk * p.lda + gm] : half(0.0h);
                }
            }
        }

        if (!transB) {
            const uint gk = k0 + bRow;
            if (gk < p.K) {
                if (bn + bCol + 8u <= p.N && bVecOk) {
                    *(threadgroup uint4 *)(Bs + bRow * SB + bCol) =
                        *(device const uint4 *)(Bb + gk * p.ldb + (bn + bCol));
                } else {
                    #pragma unroll
                    for (uint e = 0; e < 8; ++e) {
                        const uint gn = bn + bCol + e;
                        Bs[bRow * SB + bCol + e] = (gn < p.N) ? Bb[gk * p.ldb + gn] : half(0.0h);
                    }
                }
            } else {
                *(threadgroup uint4 *)(Bs + bRow * SB + bCol) = uint4(0u);
            }
        } else {
            const uint gn = bn + tbRow;
            #pragma unroll
            for (uint e = 0; e < 8; ++e) {
                const uint kLoc = tbCol + e;
                const uint gk = k0 + kLoc;
                Bs[kLoc * SB + tbRow] = (gn < p.N && gk < p.K) ? Bb[gn * p.ldb + gk] : half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        COMPUTE_128x64_NN(As, Bs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(As);
    const uint lane = tid & 31u;
    const uint wBase = simd_id * 256u;
    const uint stRow = lane >> 2;
    const uint stCol = (lane & 3u) << 3;
    const bool hasBeta = (p.beta != 0.0f);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_store(Cacc[i][j], Cs + wBase + j * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint gm = bm + wm + i * 8u + stRow;
        if (gm < p.M) {
            const uint gnBase = bn + wn + stCol;
            #pragma unroll
            for (uint e = 0; e < 8; ++e) {
                const uint gn = gnBase + e;
                if (gn < p.N) {
                    float v = p.alpha * Cs[wBase + stRow * 32u + stCol + e];
                    if (hasBeta) {
                        v += p.beta * float(Cb[gm * p.ldc + gn]);
                    }
                    Cb[gm * p.ldc + gn] = OutT(v);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void nvgemm_f16_f32_128x64_gen(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device half *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half As[128u * 40u];
    threadgroup half Bs[32u * 72u];
    nvgemm_f16_gen_impl<half>(A, B, C, p, As, Bs, tgid, tid, simd_id);
}

kernel void nvgemm_f16_to_f32_128x64_gen(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half As[128u * 40u];
    threadgroup half Bs[32u * 72u];
    nvgemm_f16_gen_impl<float>(A, B, C, p, As, Bs, tgid, tid, simd_id);
}

// -----------------------------------------------------------------------------
// 5. Fast aligned NN 64x64x32 FP32 Dual-Half (21-bit precision, F32 Chi & Clo -> zero overflow!)
// -----------------------------------------------------------------------------
#define COMPUTE_DUAL_64x64(B_IS_TRANSPOSED) \
    do { \
        _Pragma("unroll") \
        for (uint kk = 0u; kk < 32u; kk += 16u) { \
            simdgroup_half8x8 Ah0[4], Ah1[4], Al0[4], Al1[4]; \
            _Pragma("unroll") \
            for (uint i = 0; i < 4; ++i) { \
                simdgroup_load(Ah0[i], AsHi + (wm + i * 8u) * SA + kk, SA); \
                simdgroup_load(Ah1[i], AsHi + (wm + i * 8u) * SA + kk + 8u, SA); \
                simdgroup_load(Al0[i], AsLo + (wm + i * 8u) * SA + kk, SA); \
                simdgroup_load(Al1[i], AsLo + (wm + i * 8u) * SA + kk + 8u, SA); \
            } \
            _Pragma("unroll") \
            for (uint j = 0; j < 2; ++j) { \
                simdgroup_half8x8 Bh0, Bh1, Bl0, Bl1; \
                if (B_IS_TRANSPOSED) { \
                    simdgroup_load(Bh0, BsHi + (wn + j * 8u) * SB + kk, SB, ulong2(0), true); \
                    simdgroup_load(Bh1, BsHi + (wn + j * 8u) * SB + kk + 8u, SB, ulong2(0), true); \
                    simdgroup_load(Bl0, BsLo + (wn + j * 8u) * SB + kk, SB, ulong2(0), true); \
                    simdgroup_load(Bl1, BsLo + (wn + j * 8u) * SB + kk + 8u, SB, ulong2(0), true); \
                } else { \
                    simdgroup_load(Bh0, BsHi + kk * SB + (wn + j * 8u), SB); \
                    simdgroup_load(Bh1, BsHi + (kk + 8u) * SB + (wn + j * 8u), SB); \
                    simdgroup_load(Bl0, BsLo + kk * SB + (wn + j * 8u), SB); \
                    simdgroup_load(Bl1, BsLo + (kk + 8u) * SB + (wn + j * 8u), SB); \
                } \
                _Pragma("unroll") \
                for (uint i = 0; i < 4; i += 2) { \
                    simdgroup_multiply_accumulate(Chi[i][j],     Ah0[i],     Bh0, Chi[i][j]); \
                    simdgroup_multiply_accumulate(Chi[i + 1][j], Ah0[i + 1], Bh0, Chi[i + 1][j]); \
                    simdgroup_multiply_accumulate(Chi[i][j],     Ah1[i],     Bh1, Chi[i][j]); \
                    simdgroup_multiply_accumulate(Chi[i + 1][j], Ah1[i + 1], Bh1, Chi[i + 1][j]); \
                    simdgroup_multiply_accumulate(Clo[i][j],     Ah0[i],     Bl0, Clo[i][j]); \
                    simdgroup_multiply_accumulate(Clo[i + 1][j], Ah0[i + 1], Bl0, Clo[i + 1][j]); \
                    simdgroup_multiply_accumulate(Clo[i][j],     Ah1[i],     Bl1, Clo[i][j]); \
                    simdgroup_multiply_accumulate(Clo[i + 1][j], Ah1[i + 1], Bl1, Clo[i + 1][j]); \
                    simdgroup_multiply_accumulate(Clo[i][j],     Al0[i],     Bh0, Clo[i][j]); \
                    simdgroup_multiply_accumulate(Clo[i + 1][j], Al0[i + 1], Bh0, Clo[i + 1][j]); \
                    simdgroup_multiply_accumulate(Clo[i][j],     Al1[i],     Bh1, Clo[i][j]); \
                    simdgroup_multiply_accumulate(Clo[i + 1][j], Al1[i + 1], Bh1, Clo[i + 1][j]); \
                } \
            } \
        } \
    } while (0)

kernel void nvgemm_f32_dual_64x64_nn(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    SWIZZLE_TILE(64u, 64u, bm, bn);
    const uint batch = tgid.z;
    device const float *Ab = A + batch * p.strideA;
    device const float *Bb = B + batch * p.strideB;
    device float *Cb = C + batch * p.strideC;

    constexpr uint SA = 40u;
    constexpr uint SB = 72u;
    threadgroup half AsHi[64u * SA];
    threadgroup half AsLo[64u * SA];
    threadgroup half BsHi[32u * SB];
    threadgroup half BsLo[32u * SB];

    const uint wm = (simd_id >> 2) * 32u;
    const uint wn = (simd_id & 3u) * 16u;

    simdgroup_float8x8 Chi[4][2];
    simdgroup_float8x8 Clo[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            Chi[i][j] = simdgroup_float8x8(0.0f);
            Clo[i][j] = simdgroup_float8x8(0.0f);
        }

    const uint aRow0 = tid >> 3;        // 0..31
    const uint aCol = (tid & 7u) << 2;  // 0..28
    const uint bRow0 = tid >> 4;        // 0..15
    const uint bCol = (tid & 15u) << 2; // 0..60

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint row = aRow0 + r * 32u;
            half4 hv, lv;
            split_f32_dual4(*(device const float4 *)(Ab + (bm + row) * p.lda + (k0 + aCol)), hv, lv);
            *(threadgroup half4 *)(AsHi + row * SA + aCol) = hv;
            *(threadgroup half4 *)(AsLo + row * SA + aCol) = lv;
        }
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint row = bRow0 + r * 16u;
            half4 hv, lv;
            split_f32_dual4(*(device const float4 *)(Bb + (k0 + row) * p.ldb + (bn + bCol)), hv, lv);
            *(threadgroup half4 *)(BsHi + row * SB + bCol) = hv;
            *(threadgroup half4 *)(BsLo + row * SB + bCol) = lv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        COMPUTE_DUAL_64x64(false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *CsHi = reinterpret_cast<threadgroup float *>(AsHi);
    threadgroup float *CsLo = reinterpret_cast<threadgroup float *>(AsLo);
    const uint lane = tid & 31u;
    const uint wBase = simd_id * 128u;
    const uint stRow = lane >> 2;
    const uint stCol = (lane & 3u) << 2;
    const bool hasBeta = (p.beta != 0.0f);
    constexpr float kLoInvScale = 1.0f / 2048.0f;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(Chi[i][j], CsHi + wBase + j * 8u, 16u);
            simdgroup_store(Clo[i][j], CsLo + wBase + j * 8u, 16u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint gm = bm + wm + i * 8u + stRow;
        const uint gn = bn + wn + stCol;
        float4 hi = *(threadgroup float4 *)(CsHi + wBase + stRow * 16u + stCol);
        float4 lo = *(threadgroup float4 *)(CsLo + wBase + stRow * 16u + stCol);
        float4 out = (hi + lo * kLoInvScale) * p.alpha;
        if (hasBeta) {
            out += *(device const float4 *)(Cb + gm * p.ldc + gn) * p.beta;
        }
        *(device float4 *)(Cb + gm * p.ldc + gn) = out;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// 6. Fast aligned NT 64x64x32 FP32 Dual-Half (Y = X * W^T, 21-bit precision!)
// -----------------------------------------------------------------------------
kernel void nvgemm_f32_dual_64x64_nt(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    SWIZZLE_TILE(64u, 64u, bm, bn);
    const uint batch = tgid.z;
    device const float *Ab = A + batch * p.strideA;
    device const float *Bb = B + batch * p.strideB;
    device float *Cb = C + batch * p.strideC;

    constexpr uint SA = 40u;
    constexpr uint SB = 40u;
    threadgroup half AsHi[64u * SA];
    threadgroup half AsLo[64u * SA];
    threadgroup half BsHi[64u * SB];
    threadgroup half BsLo[64u * SB];

    const uint wm = (simd_id >> 2) * 32u;
    const uint wn = (simd_id & 3u) * 16u;

    simdgroup_float8x8 Chi[4][2];
    simdgroup_float8x8 Clo[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            Chi[i][j] = simdgroup_float8x8(0.0f);
            Clo[i][j] = simdgroup_float8x8(0.0f);
        }

    const uint aRow0 = tid >> 3;
    const uint aCol = (tid & 7u) << 2;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint row = aRow0 + r * 32u;
            half4 hv, lv;
            split_f32_dual4(*(device const float4 *)(Ab + (bm + row) * p.lda + (k0 + aCol)), hv, lv);
            *(threadgroup half4 *)(AsHi + row * SA + aCol) = hv;
            *(threadgroup half4 *)(AsLo + row * SA + aCol) = lv;
            split_f32_dual4(*(device const float4 *)(Bb + (bn + row) * p.ldb + (k0 + aCol)), hv, lv);
            *(threadgroup half4 *)(BsHi + row * SB + aCol) = hv;
            *(threadgroup half4 *)(BsLo + row * SB + aCol) = lv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        COMPUTE_DUAL_64x64(true);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *CsHi = reinterpret_cast<threadgroup float *>(AsHi);
    threadgroup float *CsLo = reinterpret_cast<threadgroup float *>(AsLo);
    const uint lane = tid & 31u;
    const uint wBase = simd_id * 128u;
    const uint stRow = lane >> 2;
    const uint stCol = (lane & 3u) << 2;
    const bool hasBeta = (p.beta != 0.0f);
    constexpr float kLoInvScale = 1.0f / 2048.0f;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(Chi[i][j], CsHi + wBase + j * 8u, 16u);
            simdgroup_store(Clo[i][j], CsLo + wBase + j * 8u, 16u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint gm = bm + wm + i * 8u + stRow;
        const uint gn = bn + wn + stCol;
        float4 hi = *(threadgroup float4 *)(CsHi + wBase + stRow * 16u + stCol);
        float4 lo = *(threadgroup float4 *)(CsLo + wBase + stRow * 16u + stCol);
        float4 out = (hi + lo * kLoInvScale) * p.alpha;
        if (hasBeta) {
            out += *(device const float4 *)(Cb + gm * p.ldc + gn) * p.beta;
        }
        *(device float4 *)(Cb + gm * p.ldc + gn) = out;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// 7. General 64x64x32 FP32 Dual-Half (ALL 4 transpose modes, odd M/N/K, 21-bit precision!)
// -----------------------------------------------------------------------------
kernel void nvgemm_f32_dual_64x64_gen(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    SWIZZLE_TILE(64u, 64u, bm, bn);
    const uint batch = tgid.z;
    device const float *Ab = A + p.elemOffA + batch * p.strideA;
    device const float *Bb = B + p.elemOffB + batch * p.strideB;
    device float *Cb = C + p.elemOffC + batch * p.strideC;

    constexpr uint SA = 40u;
    constexpr uint SB = 72u;
    threadgroup half AsHi[64u * SA];
    threadgroup half AsLo[64u * SA];
    threadgroup half BsHi[32u * SB];
    threadgroup half BsLo[32u * SB];

    const uint wm = (simd_id >> 2) * 32u;
    const uint wn = (simd_id & 3u) * 16u;

    simdgroup_float8x8 Chi[4][2];
    simdgroup_float8x8 Clo[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            Chi[i][j] = simdgroup_float8x8(0.0f);
            Clo[i][j] = simdgroup_float8x8(0.0f);
        }

    const bool transA = (p.flags & 1u) != 0u;
    const bool transB = (p.flags & 2u) != 0u;
    const bool aVecOk = (p.flags & 4u) != 0u;
    const bool bVecOk = (p.flags & 8u) != 0u;

    const uint aRow0 = tid >> 3;        // 0..31 (2 rows -> 64)
    const uint aCol = (tid & 7u) << 2;  // 0..28
    const uint bRow0 = tid >> 4;        // 0..15 (2 rows -> 32)
    const uint bCol = (tid & 15u) << 2; // 0..60

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (!transA) {
            const bool kFull = (k0 + 32u <= p.K) && aVecOk;
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                const uint row = aRow0 + r * 32u;
                const uint gm = bm + row;
                if (gm < p.M) {
                    if (kFull) {
                        half4 hv, lv;
                        split_f32_dual4(*(device const float4 *)(Ab + gm * p.lda + (k0 + aCol)), hv, lv);
                        *(threadgroup half4 *)(AsHi + row * SA + aCol) = hv;
                        *(threadgroup half4 *)(AsLo + row * SA + aCol) = lv;
                    } else {
                        #pragma unroll
                        for (uint e = 0; e < 4; ++e) {
                            const uint gk = k0 + aCol + e;
                            float fv = (gk < p.K) ? Ab[gm * p.lda + gk] : 0.0f;
                            half hv, lv;
                            split_f32_dual1(fv, hv, lv);
                            AsHi[row * SA + aCol + e] = hv;
                            AsLo[row * SA + aCol + e] = lv;
                        }
                    }
                } else {
                    *(threadgroup half4 *)(AsHi + row * SA + aCol) = half4(0.0h);
                    *(threadgroup half4 *)(AsLo + row * SA + aCol) = half4(0.0h);
                }
            }
        } else {
            // transA: A is [K, M], coalesced across m (bCol = 0..60, bRow0 + r*16 = kLoc 0..31)
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                const uint kLoc = bRow0 + r * 16u;
                const uint gk = k0 + kLoc;
                #pragma unroll
                for (uint e = 0; e < 4; ++e) {
                    const uint mLoc = bCol + e;
                    const uint gm = bm + mLoc;
                    float fv = (gk < p.K && gm < p.M) ? Ab[gk * p.lda + gm] : 0.0f;
                    half hv, lv;
                    split_f32_dual1(fv, hv, lv);
                    AsHi[mLoc * SA + kLoc] = hv;
                    AsLo[mLoc * SA + kLoc] = lv;
                }
            }
        }

        if (!transB) {
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                const uint kLoc = bRow0 + r * 16u;
                const uint gk = k0 + kLoc;
                if (gk < p.K) {
                    if (bn + bCol + 4u <= p.N && bVecOk) {
                        half4 hv, lv;
                        split_f32_dual4(*(device const float4 *)(Bb + gk * p.ldb + (bn + bCol)), hv, lv);
                        *(threadgroup half4 *)(BsHi + kLoc * SB + bCol) = hv;
                        *(threadgroup half4 *)(BsLo + kLoc * SB + bCol) = lv;
                    } else {
                        #pragma unroll
                        for (uint e = 0; e < 4; ++e) {
                            const uint gn = bn + bCol + e;
                            float fv = (gn < p.N) ? Bb[gk * p.ldb + gn] : 0.0f;
                            half hv, lv;
                            split_f32_dual1(fv, hv, lv);
                            BsHi[kLoc * SB + bCol + e] = hv;
                            BsLo[kLoc * SB + bCol + e] = lv;
                        }
                    }
                } else {
                    *(threadgroup half4 *)(BsHi + kLoc * SB + bCol) = half4(0.0h);
                    *(threadgroup half4 *)(BsLo + kLoc * SB + bCol) = half4(0.0h);
                }
            }
        } else {
            // transB: B is [N, K], coalesced across k (aRow0 + r*32 = nLoc 0..63, aCol = kLoc 0..28)
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                const uint nLoc = aRow0 + r * 32u;
                const uint gn = bn + nLoc;
                #pragma unroll
                for (uint e = 0; e < 4; ++e) {
                    const uint kLoc = aCol + e;
                    const uint gk = k0 + kLoc;
                    float fv = (gn < p.N && gk < p.K) ? Bb[gn * p.ldb + gk] : 0.0f;
                    half hv, lv;
                    split_f32_dual1(fv, hv, lv);
                    BsHi[kLoc * SB + nLoc] = hv;
                    BsLo[kLoc * SB + nLoc] = lv;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        COMPUTE_DUAL_64x64(false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *CsHi = reinterpret_cast<threadgroup float *>(AsHi);
    threadgroup float *CsLo = reinterpret_cast<threadgroup float *>(AsLo);
    const uint lane = tid & 31u;
    const uint wBase = simd_id * 128u;
    const uint stRow = lane >> 2;
    const uint stCol = (lane & 3u) << 2;
    const bool hasBeta = (p.beta != 0.0f);
    constexpr float kLoInvScale = 1.0f / 2048.0f;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(Chi[i][j], CsHi + wBase + j * 8u, 16u);
            simdgroup_store(Clo[i][j], CsLo + wBase + j * 8u, 16u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint gm = bm + wm + i * 8u + stRow;
        if (gm < p.M) {
            const uint gnBase = bn + wn + stCol;
            #pragma unroll
            for (uint e = 0; e < 4; ++e) {
                const uint gn = gnBase + e;
                if (gn < p.N) {
                    float v = (CsHi[wBase + stRow * 16u + stCol + e] +
                               CsLo[wBase + stRow * 16u + stCol + e] * kLoInvScale) * p.alpha;
                    if (hasBeta) {
                        v += Cb[gm * p.ldc + gn] * p.beta;
                    }
                    Cb[gm * p.ldc + gn] = v;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// 8. Opt-in Fast-TF32 128x64x32 NN Ping-Pong (NVMTL_NVGEMM_FP32=tf32, ~10.4-11 TFLOPS)
// -----------------------------------------------------------------------------
kernel void nvgemm_f32_fast_128x64_nn_pp(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    SWIZZLE_TILE(128u, 64u, bm, bn);
    const uint batch = tgid.z;
    device const float *Ab = A + batch * p.strideA;
    device const float *Bb = B + batch * p.strideB;
    device float *Cb = C + batch * p.strideC;

    constexpr uint SA = 40u;
    constexpr uint SB = 72u;
    threadgroup half As0[128u * SA];
    threadgroup half As1[128u * SA];
    threadgroup half Bs0[32u * SB];
    threadgroup half Bs1[32u * SB];

    const uint wm = (simd_id >> 1) * 32u;
    const uint wn = (simd_id & 1u) * 32u;

    simdgroup_float8x8 Cacc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            Cacc[i][j] = simdgroup_float8x8(0.0f);

    const uint aRow0 = tid >> 3;
    const uint aCol = (tid & 7u) << 2;
    const uint bRow0 = tid >> 4;
    const uint bCol = (tid & 15u) << 2;

    #pragma unroll
    for (uint r = 0; r < 4; ++r)
        *(threadgroup half4 *)(As0 + (aRow0 + r * 32u) * SA + aCol) =
            half4(*(device const float4 *)(Ab + (bm + aRow0 + r * 32u) * p.lda + aCol));
    #pragma unroll
    for (uint r = 0; r < 2; ++r)
        *(threadgroup half4 *)(Bs0 + (bRow0 + r * 16u) * SB + bCol) =
            half4(*(device const float4 *)(Bb + (bRow0 + r * 16u) * p.ldb + (bn + bCol)));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= p.K; k0 += 64u) {
        half4 aR[4], bR[2];
        #pragma unroll
        for (uint r = 0; r < 4; ++r)
            aR[r] = half4(*(device const float4 *)(Ab + (bm + aRow0 + r * 32u) * p.lda + (k0 + 32u + aCol)));
        #pragma unroll
        for (uint r = 0; r < 2; ++r)
            bR[r] = half4(*(device const float4 *)(Bb + (k0 + 32u + bRow0 + r * 16u) * p.ldb + (bn + bCol)));

        COMPUTE_128x64_NN(As0, Bs0);

        #pragma unroll
        for (uint r = 0; r < 4; ++r) *(threadgroup half4 *)(As1 + (aRow0 + r * 32u) * SA + aCol) = aR[r];
        #pragma unroll
        for (uint r = 0; r < 2; ++r) *(threadgroup half4 *)(Bs1 + (bRow0 + r * 16u) * SB + bCol) = bR[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool hasMore = (k0 + 64u < p.K);
        if (hasMore) {
            #pragma unroll
            for (uint r = 0; r < 4; ++r)
                aR[r] = half4(*(device const float4 *)(Ab + (bm + aRow0 + r * 32u) * p.lda + (k0 + 64u + aCol)));
            #pragma unroll
            for (uint r = 0; r < 2; ++r)
                bR[r] = half4(*(device const float4 *)(Bb + (k0 + 64u + bRow0 + r * 16u) * p.ldb + (bn + bCol)));
        }

        COMPUTE_128x64_NN(As1, Bs1);

        if (hasMore) {
            #pragma unroll
            for (uint r = 0; r < 4; ++r) *(threadgroup half4 *)(As0 + (aRow0 + r * 32u) * SA + aCol) = aR[r];
            #pragma unroll
            for (uint r = 0; r < 2; ++r) *(threadgroup half4 *)(Bs0 + (bRow0 + r * 16u) * SB + bCol) = bR[r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < p.K) {
        COMPUTE_128x64_NN(As0, Bs0);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(As0);
    const uint lane = tid & 31u;
    const uint wBase = simd_id * 256u;
    const uint stRow = lane >> 2;
    const uint stCol = (lane & 3u) << 3;
    const bool hasBeta = (p.beta != 0.0f);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_store(Cacc[i][j], Cs + wBase + j * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint gm = bm + wm + i * 8u + stRow;
        const uint gnBase = bn + wn + stCol;
        float4 v0 = *(threadgroup float4 *)(Cs + wBase + stRow * 32u + stCol) * p.alpha;
        float4 v1 = *(threadgroup float4 *)(Cs + wBase + stRow * 32u + stCol + 4u) * p.alpha;
        if (hasBeta) {
            v0 += *(device const float4 *)(Cb + gm * p.ldc + gnBase) * p.beta;
            v1 += *(device const float4 *)(Cb + gm * p.ldc + gnBase + 4u) * p.beta;
        }
        *(device float4 *)(Cb + gm * p.ldc + gnBase) = v0;
        *(device float4 *)(Cb + gm * p.ldc + gnBase + 4u) = v1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// 9. Opt-in Fast-TF32 128x64x32 General (ALL 4 transpose modes, odd M/N/K)
// -----------------------------------------------------------------------------
kernel void nvgemm_f32_fast_128x64_gen(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    SWIZZLE_TILE(128u, 64u, bm, bn);
    const uint batch = tgid.z;
    device const float *Ab = A + p.elemOffA + batch * p.strideA;
    device const float *Bb = B + p.elemOffB + batch * p.strideB;
    device float *Cb = C + p.elemOffC + batch * p.strideC;

    constexpr uint SA = 40u;
    constexpr uint SB = 72u;
    threadgroup half As[128u * SA];
    threadgroup half Bs[32u * SB];

    const uint wm = (simd_id >> 1) * 32u;
    const uint wn = (simd_id & 1u) * 32u;

    simdgroup_float8x8 Cacc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            Cacc[i][j] = simdgroup_float8x8(0.0f);

    const bool transA = (p.flags & 1u) != 0u;
    const bool transB = (p.flags & 2u) != 0u;
    const bool aVecOk = (p.flags & 4u) != 0u;
    const bool bVecOk = (p.flags & 8u) != 0u;

    const uint aRow0 = tid >> 3;        // 0..31 (4 rows -> 128)
    const uint aCol = (tid & 7u) << 2;  // 0..28
    const uint taRow0 = tid >> 5;       // 0..7 (4 rows -> 32)
    const uint taCol = (tid & 31u) << 2;// 0..124
    const uint bRow0 = tid >> 4;        // 0..15 (2 rows -> 32)
    const uint bCol = (tid & 15u) << 2; // 0..60

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (!transA) {
            const bool kFull = (k0 + 32u <= p.K) && aVecOk;
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                const uint row = aRow0 + r * 32u;
                const uint gm = bm + row;
                if (gm < p.M) {
                    if (kFull) {
                        *(threadgroup half4 *)(As + row * SA + aCol) =
                            half4(*(device const float4 *)(Ab + gm * p.lda + (k0 + aCol)));
                    } else {
                        #pragma unroll
                        for (uint e = 0; e < 4; ++e) {
                            const uint gk = k0 + aCol + e;
                            As[row * SA + aCol + e] = (gk < p.K) ? half(Ab[gm * p.lda + gk]) : half(0.0h);
                        }
                    }
                } else {
                    *(threadgroup half4 *)(As + row * SA + aCol) = half4(0.0h);
                }
            }
        } else {
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                const uint kLoc = taRow0 + r * 8u;
                const uint gk = k0 + kLoc;
                #pragma unroll
                for (uint e = 0; e < 4; ++e) {
                    const uint mLoc = taCol + e;
                    const uint gm = bm + mLoc;
                    As[mLoc * SA + kLoc] = (gk < p.K && gm < p.M) ? half(Ab[gk * p.lda + gm]) : half(0.0h);
                }
            }
        }

        if (!transB) {
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                const uint kLoc = bRow0 + r * 16u;
                const uint gk = k0 + kLoc;
                if (gk < p.K) {
                    if (bn + bCol + 4u <= p.N && bVecOk) {
                        *(threadgroup half4 *)(Bs + kLoc * SB + bCol) =
                            half4(*(device const float4 *)(Bb + gk * p.ldb + (bn + bCol)));
                    } else {
                        #pragma unroll
                        for (uint e = 0; e < 4; ++e) {
                            const uint gn = bn + bCol + e;
                            Bs[kLoc * SB + bCol + e] = (gn < p.N) ? half(Bb[gk * p.ldb + gn]) : half(0.0h);
                        }
                    }
                } else {
                    *(threadgroup half4 *)(Bs + kLoc * SB + bCol) = half4(0.0h);
                }
            }
        } else {
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                const uint nLoc = aRow0 + r * 32u;
                const uint gn = bn + nLoc;
                #pragma unroll
                for (uint e = 0; e < 4; ++e) {
                    const uint kLoc = aCol + e;
                    const uint gk = k0 + kLoc;
                    Bs[kLoc * SB + nLoc] = (gn < p.N && gk < p.K) ? half(Bb[gn * p.ldb + gk]) : half(0.0h);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        COMPUTE_128x64_NN(As, Bs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(As);
    const uint lane = tid & 31u;
    const uint wBase = simd_id * 256u;
    const uint stRow = lane >> 2;
    const uint stCol = (lane & 3u) << 3;
    const bool hasBeta = (p.beta != 0.0f);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_store(Cacc[i][j], Cs + wBase + j * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint gm = bm + wm + i * 8u + stRow;
        if (gm < p.M) {
            const uint gnBase = bn + wn + stCol;
            #pragma unroll
            for (uint e = 0; e < 8; ++e) {
                const uint gn = gnBase + e;
                if (gn < p.N) {
                    float v = p.alpha * Cs[wBase + stRow * 32u + stCol + e];
                    if (hasBeta) {
                        v += p.beta * Cb[gm * p.ldc + gn];
                    }
                    Cb[gm * p.ldc + gn] = v;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
)METAL";

} // namespace

// Protocol mirrors of MPSMatrix / MPSMatrixMultiplication (zero link dependency on MPS,
// and lets Clang emit proper x86_64 objc_msgSend_stret for 24-byte MTLOrigin returns!).
@protocol NVMTLMPSMatrixProto <NSObject>
@property(readonly, nonnull, nonatomic) id<MTLBuffer> data;
@property(readonly, nonatomic) NSUInteger offset;
@property(readonly, nonatomic) NSUInteger rows;
@property(readonly, nonatomic) NSUInteger columns;
@property(readonly, nonatomic) NSUInteger matrices;
@property(readonly, nonatomic) uint32_t dataType;
@property(readonly, nonatomic) NSUInteger rowBytes;
@property(readonly, nonatomic) NSUInteger matrixBytes;
@end

@protocol NVMTLMPSMatrixMulProto <NSObject>
@property(readonly, nonatomic) MTLOrigin resultMatrixOrigin;
@property(readonly, nonatomic) MTLOrigin leftMatrixOrigin;
@property(readonly, nonatomic) MTLOrigin rightMatrixOrigin;
@property(readonly, nonatomic) NSUInteger batchStart;
@property(readonly, nonatomic) NSUInteger batchSize;
@end

struct NVMTLMPSDimSlice {
    NSUInteger start;
    NSUInteger length;
};

@protocol NVMTLMPSNDArrayDescProto <NSObject>
@property(readonly, nonatomic) uint32_t dataType;
@property(readonly, nonatomic) NSUInteger numberOfDimensions;
- (NSUInteger)lengthOfDimension:(NSUInteger)dimensionIndex;
- (struct NVMTLMPSDimSlice)sliceRangeForDimension:(NSUInteger)dimensionIndex;
- (simd_uchar16)dimensionOrder;
@end

@protocol NVMTLMPSNDArrayProto <NSObject>
@property(readonly, nonatomic) uint32_t dataType;
@property(readonly, nonatomic) size_t dataTypeSize;
@property(readonly, nonatomic) NSUInteger numberOfDimensions;
@property(readonly, retain, nonatomic, nullable) id parent;
- (NSUInteger)lengthOfDimension:(NSUInteger)dimensionIndex;
- (id<NVMTLMPSNDArrayDescProto>)descriptor;
- (nullable id<MTLBuffer>)buffer;
- (nullable id<MTLBuffer>)dataWithCommandBuffer:(id<MTLCommandBuffer>)cmdBuf;
- (NSUInteger)offset;
- (void)makeStrideBytesInArray:(NSInteger *)strides;
@end

@protocol NVMTLMPSTempNDArrayProto <NSObject>
@property(readwrite, nonatomic) NSUInteger readCount;
@end

@protocol NVMTLMPSNDArrayMatMulProto <NSObject>
@property(readonly, nonatomic) double alpha;
@property(readonly, nonatomic) double beta;
@end

@protocol NVMTLMPSComputeEncoderProto <NSObject>
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state;
- (void)setBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
@end

@interface NVMTLTensorGemmConfig : NSObject {
  @public
    BOOL transLeft;
    BOOL transRight;
    NSUInteger M;
    NSUInteger N;
    NSUInteger K;
    double alpha;
    double beta;
}
@end

@implementation NVMTLTensorGemmConfig
@end

@interface NVMTLTensorGemmContext : NSObject {
  @public
    std::mutex lock;
    int readyState; // -1 uninit, 0 failed/disabled, 1 library loaded
    id<MTLLibrary> library;
    NSMutableArray *pipelines; // kGemmNumKernels entries (id<MTLComputePipelineState> or NSNull)
}
@end

@implementation NVMTLTensorGemmContext
- (instancetype)init {
    self = [super init];
    if (self) {
        readyState = -1;
        library = nil;
        pipelines = [[NSMutableArray alloc] initWithCapacity:kGemmNumKernels];
        for (int i = 0; i < kGemmNumKernels; ++i) {
            [pipelines addObject:[NSNull null]];
        }
    }
    return self;
}
@end

namespace {

static char kGemmConfigAssocKey = 0;
static char kGemmContextAssocKey = 0;

static NVMTLTensorGemmContext *gemmContextForDevice(id<MTLDevice> dev) {
    if (!dev) {
        return nil;
    }
    static std::mutex sCtxMu;
    std::lock_guard<std::mutex> g(sCtxMu);
    NVMTLTensorGemmContext *ctx = objc_getAssociatedObject(dev, &kGemmContextAssocKey);
    if (!ctx) {
        ctx = [[NVMTLTensorGemmContext alloc] init];
        objc_setAssociatedObject(dev, &kGemmContextAssocKey, ctx, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return ctx;
}

static NSString *kernelNameForId(NVMTLGemmKernelId kid) {
    static NSString *const kNames[kGemmNumKernels] = {
        @"nvgemm_f16_f32_128x128_nn_pp",
        @"nvgemm_f16_f32_128x128_nt_pp",
        @"nvgemm_f16_f16_128x128_nn_pp",
        @"nvgemm_f16_f32_128x64_gen",
        @"nvgemm_f16_to_f32_128x64_gen",
        @"nvgemm_f32_dual_64x64_nn",
        @"nvgemm_f32_dual_64x64_nt",
        @"nvgemm_f32_dual_64x64_gen",
        @"nvgemm_f32_fast_128x64_nn_pp",
        @"nvgemm_f32_fast_128x64_gen",
    };
    return (kid >= 0 && kid < kGemmNumKernels) ? kNames[kid] : nil;
}

// Compile MTLLibrary once per device, and lazily compile individual PSOs on first use
// so an FP16-only workload never pays compile time for FP32 kernels (and vice versa).
static id<MTLComputePipelineState> gemmPipelineFor(id<MTLDevice> dev, NVMTLGemmKernelId kid) {
    if (!dev || kid < 0 || kid >= kGemmNumKernels) {
        return nil;
    }
    NVMTLTensorGemmContext *ctx = gemmContextForDevice(dev);
    if (!ctx) {
        return nil;
    }
    std::lock_guard<std::mutex> g(ctx->lock);
    if (ctx->readyState == 0) {
        return nil;
    }
    if (ctx->readyState < 0) {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kTensorGemmMslSource options:opts error:&err];
        if (!lib) {
            if (envGemmLogEnabled()) {
                fprintf(stderr, "[NVMTLTensorGemm] MSL compile failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown");
            }
            ctx->readyState = 0;
            return nil;
        }
        ctx->library = lib;
        ctx->readyState = 1;
    }

    id existing = ctx->pipelines[static_cast<NSUInteger>(kid)];
    if (existing && existing != [NSNull null]) {
        return static_cast<id<MTLComputePipelineState>>(existing);
    }

    NSString *name = kernelNameForId(kid);
    id<MTLFunction> fn = name ? [ctx->library newFunctionWithName:name] : nil;
    if (!fn) {
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        if (envGemmLogEnabled()) {
            fprintf(stderr, "[NVMTLTensorGemm] PSO compile failed for %s: %s\n",
                    name.UTF8String, err ? err.localizedDescription.UTF8String : "unknown");
        }
        return nil;
    }
    ctx->pipelines[static_cast<NSUInteger>(kid)] = pso;
    return pso;
}

typedef id (*OrigInitFullIMP)(
    __attribute__((ns_consumed)) id, SEL, id<MTLDevice>, BOOL, BOOL, NSUInteger, NSUInteger, NSUInteger, double, double)
    __attribute__((ns_returns_retained));
typedef id (*OrigInitSimpleIMP)(__attribute__((ns_consumed)) id, SEL, id<MTLDevice>, NSUInteger, NSUInteger, NSUInteger)
    __attribute__((ns_returns_retained));
typedef id (*OrigCopyIMP)(id, SEL, NSZone *, id<MTLDevice>) __attribute__((ns_returns_retained));
using OrigEncodeIMP = void (*)(id, SEL, id<MTLCommandBuffer>, id, id, id);
using OrigNDArrayEncodeIMP = void (*)(id, SEL, id, id<MTLCommandBuffer>, NSArray *, id, id, id);

static std::atomic<OrigInitFullIMP> sOrigInitFull {nullptr};
static std::atomic<OrigInitSimpleIMP> sOrigInitSimple {nullptr};
static std::atomic<OrigCopyIMP> sOrigCopy {nullptr};
static std::atomic<OrigEncodeIMP> sOrigEncode {nullptr};
static std::atomic<OrigNDArrayEncodeIMP> sOrigNDArrayEncode {nullptr};
static Class sClsNDArrayMatMul = Nil;
static Class sClsTempNDArray = Nil;

static std::atomic<bool> sInstalledMatrix {false};
static std::atomic<bool> sInstalledNDArray {false};
static std::atomic<bool> sDyldHooked {false};
static std::atomic<bool> sInstallDispatchPending {false};
static std::mutex sInstallMu;

static void attachGemmConfig(id selfObj,
                             BOOL transLeft,
                             BOOL transRight,
                             NSUInteger M,
                             NSUInteger N,
                             NSUInteger K,
                             double alpha,
                             double beta) {
    if (!selfObj) {
        return;
    }
    NVMTLTensorGemmConfig *cfg = [[NVMTLTensorGemmConfig alloc] init];
    cfg->transLeft = transLeft;
    cfg->transRight = transRight;
    cfg->M = M;
    cfg->N = N;
    cfg->K = K;
    cfg->alpha = alpha;
    cfg->beta = beta;
    objc_setAssociatedObject(selfObj, &kGemmConfigAssocKey, cfg, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static id hookedInitFull(__attribute__((ns_consumed)) id self,
                         SEL _cmd,
                         id<MTLDevice> device,
                         BOOL transposeLeft,
                         BOOL transposeRight,
                         NSUInteger resultRows,
                         NSUInteger resultColumns,
                         NSUInteger interiorColumns,
                         double alpha,
                         double beta) NS_RETURNS_RETAINED {
    OrigInitFullIMP orig = sOrigInitFull.load(std::memory_order_acquire);
    if (!orig) {
        return nil;
    }
    id obj = orig(self, _cmd, device, transposeLeft, transposeRight, resultRows, resultColumns, interiorColumns, alpha,
                  beta);
    if (obj) {
        attachGemmConfig(obj, transposeLeft, transposeRight, resultRows, resultColumns, interiorColumns, alpha, beta);
    }
    return obj;
}

static id hookedInitSimple(__attribute__((ns_consumed)) id self,
                           SEL _cmd,
                           id<MTLDevice> device,
                           NSUInteger resultRows,
                           NSUInteger resultColumns,
                           NSUInteger interiorColumns) NS_RETURNS_RETAINED {
    OrigInitSimpleIMP orig = sOrigInitSimple.load(std::memory_order_acquire);
    if (!orig) {
        return nil;
    }
    id obj = orig(self, _cmd, device, resultRows, resultColumns, interiorColumns);
    if (obj && !objc_getAssociatedObject(obj, &kGemmConfigAssocKey)) {
        attachGemmConfig(obj, NO, NO, resultRows, resultColumns, interiorColumns, 1.0, 0.0);
    }
    return obj;
}

static id hookedCopyWithZoneDevice(id self, SEL _cmd, NSZone *zone, id<MTLDevice> device) NS_RETURNS_RETAINED {
    OrigCopyIMP orig = sOrigCopy.load(std::memory_order_acquire);
    if (!orig) {
        return nil;
    }
    id copy = orig(self, _cmd, zone, device);
    if (copy) {
        NVMTLTensorGemmConfig *origCfg = objc_getAssociatedObject(self, &kGemmConfigAssocKey);
        if (origCfg) {
            attachGemmConfig(copy, origCfg->transLeft, origCfg->transRight, origCfg->M, origCfg->N, origCfg->K,
                             origCfg->alpha, origCfg->beta);
        }
    }
    return copy;
}

static bool encodeTensorGemmCore(id<MTLDevice> apiDev,
                                 id<MTLCommandBuffer> commandBuffer,
                                 id existingEncoder,
                                 const char *tag,
                                 uint32_t dtA,
                                 uint32_t dtB,
                                 uint32_t dtC,
                                 BOOL transLeft,
                                 BOOL transRight,
                                 NSUInteger M,
                                 NSUInteger N,
                                 NSUInteger K,
                                 NSUInteger effBatch,
                                 double alpha,
                                 double beta,
                                 id<MTLBuffer> bufA,
                                 uint64_t offA,
                                 NSUInteger rbA,
                                 NSUInteger mbA,
                                 id<MTLBuffer> bufB,
                                 uint64_t offB,
                                 NSUInteger rbB,
                                 NSUInteger mbB,
                                 id<MTLBuffer> bufC,
                                 uint64_t offC,
                                 NSUInteger rbC,
                                 NSUInteger mbC) {
    if (M == 0u || N == 0u || K == 0u || effBatch == 0u || effBatch > 65535u) {
        return false;
    }
    if (M > 0x7fffffffu || N > 0x7fffffffu || K > 0x7fffffffu) {
        return false;
    }
    const bool isF16In = (dtA == kMPSDataTypeFloat16 && dtB == kMPSDataTypeFloat16 &&
                          (dtC == kMPSDataTypeFloat16 || dtC == kMPSDataTypeFloat32));
    const bool isF32In = (dtA == kMPSDataTypeFloat32 && dtB == kMPSDataTypeFloat32 && dtC == kMPSDataTypeFloat32);
    if (!isF16In && !isF32In) {
        return false;
    }
    const NVMTLGemmFp32Mode fp32Mode = envFp32Mode();
    if (isF32In && fp32Mode == kFp32ModeOff) {
        return false;
    }

    const __uint128_t totalWork =
        static_cast<__uint128_t>(M) * static_cast<__uint128_t>(N) * static_cast<__uint128_t>(K) * effBatch;
    if (totalWork < kMinTensorGemmWork || effBatch > 0xffffffffull) {
        return false;
    }
    if (!bufA || !bufB || !bufC) {
        return false;
    }

    const NSUInteger elemA = (dtA == kMPSDataTypeFloat16) ? 2u : 4u;
    const NSUInteger elemB = (dtB == kMPSDataTypeFloat16) ? 2u : 4u;
    const NSUInteger elemC = (dtC == kMPSDataTypeFloat16) ? 2u : 4u;
    if (rbA == 0u || rbB == 0u || rbC == 0u ||
        (rbA % elemA) != 0u || (rbB % elemB) != 0u || (rbC % elemC) != 0u ||
        (mbA % elemA) != 0u || (mbB % elemB) != 0u || (mbC % elemC) != 0u) {
        return false;
    }

    const NSUInteger reqRowsA = transLeft ? K : M;
    const NSUInteger reqColsA = transLeft ? M : K;
    const NSUInteger reqRowsB = transRight ? N : K;
    const NSUInteger reqColsB = transRight ? K : N;
    const __uint128_t needA = static_cast<__uint128_t>(offA) + static_cast<__uint128_t>(effBatch - 1u) * mbA +
                              static_cast<__uint128_t>(reqRowsA - 1u) * rbA + static_cast<__uint128_t>(reqColsA) * elemA;
    const __uint128_t needB = static_cast<__uint128_t>(offB) + static_cast<__uint128_t>(effBatch - 1u) * mbB +
                              static_cast<__uint128_t>(reqRowsB - 1u) * rbB + static_cast<__uint128_t>(reqColsB) * elemB;
    const __uint128_t needC = static_cast<__uint128_t>(offC) + static_cast<__uint128_t>(effBatch - 1u) * mbC +
                              static_cast<__uint128_t>(M - 1u) * rbC + static_cast<__uint128_t>(N) * elemC;
    if (needA > bufA.length || needB > bufB.length || needC > bufC.length) {
        return false;
    }

    const uint64_t lda = rbA / elemA;
    const uint64_t ldb = rbB / elemB;
    const uint64_t ldc = rbC / elemC;
    const uint64_t strideA = mbA / elemA;
    const uint64_t strideB = mbB / elemB;
    const uint64_t strideC = mbC / elemC;
    const __uint128_t maxElemA =
        static_cast<__uint128_t>(effBatch - 1u) * strideA + static_cast<__uint128_t>(reqRowsA - 1u) * lda + reqColsA;
    const __uint128_t maxElemB =
        static_cast<__uint128_t>(effBatch - 1u) * strideB + static_cast<__uint128_t>(reqRowsB - 1u) * ldb + reqColsB;
    const __uint128_t maxElemC =
        static_cast<__uint128_t>(effBatch - 1u) * strideC + static_cast<__uint128_t>(M - 1u) * ldc + N;
    if (lda > 0xffffffffull || ldb > 0xffffffffull || ldc > 0xffffffffull ||
        strideA > 0xffffffffull || strideB > 0xffffffffull || strideC > 0xffffffffull ||
        maxElemA > 0xffffffffull || maxElemB > 0xffffffffull || maxElemC > 0xffffffffull) {
        return false;
    }

    const bool aAlign16 = ((offA & 15ull) == 0ull) && ((rbA & 15u) == 0u) && ((mbA & 15u) == 0u);
    const bool bAlign16 = ((offB & 15ull) == 0ull) && ((rbB & 15u) == 0u) && ((mbB & 15u) == 0u);
    const bool cAlign16 = ((offC & 15ull) == 0ull) && ((rbC & 15u) == 0u) && ((mbC & 15u) == 0u);
    const bool allAlign16 = aAlign16 && bAlign16 && cAlign16;

    id rawApiDev = nvmtlUnwrapProxy(apiDev);
    NVMTLDevice *nvDev = (rawApiDev && [rawApiDev isKindOfClass:[NVMTLDevice class]])
                             ? static_cast<NVMTLDevice *>(rawApiDev)
                             : nil;
    const uint8_t devSm = (nvDev && nvDev.hwInfo) ? nvDev.hwInfo->sm : 86u;
    const uint32_t smCount =
        (nvDev && nvDev.hwInfo && nvDev.hwInfo->tpc_count > 0u) ? (nvDev.hwInfo->tpc_count * 2u) : 20u;
    const uint32_t smemCap =
        (nvDev && nvDev.hwInfo && nvDev.hwInfo->metal_shared_bytes > 0u) ? nvDev.hwInfo->metal_shared_bytes : 49152u;

    // Select optimal kernel and tile geometry scaled to GPU SM count and shared memory.
    NVMTLGemmKernelId kid = kGemmF16F32_128x64_Gen;
    uint32_t tileM = 128u;
    uint32_t tileN = 64u;

    if (isF16In) {
        const bool outF16 = (dtC == kMPSDataTypeFloat16);
        const uint64_t tiles128x128 = (static_cast<uint64_t>(M) / 128ull) * (static_cast<uint64_t>(N) / 128ull) *
                                      static_cast<uint64_t>(effBatch);
        const bool prefer128x128 = (smemCap >= 36864u) && (tiles128x128 >= 4ull);
        if (outF16 && allAlign16 && !transLeft && prefer128x128 &&
            (M % 128u) == 0u && (N % 128u) == 0u && (K % 32u) == 0u && K >= 32u) {
            if (!transRight) {
                kid = envF16AccEnabled() ? kGemmF16F16_128x128_NN : kGemmF16F32_128x128_NN;
                tileM = 128u;
                tileN = 128u;
            } else {
                kid = kGemmF16F32_128x128_NT;
                tileM = 128u;
                tileN = 128u;
            }
        } else {
            kid = outF16 ? kGemmF16F32_128x64_Gen : kGemmF16ToF32_128x64_Gen;
            tileM = 128u;
            tileN = 64u;
        }
    } else {
        // FP32 path: default = 21-bit full-precision Dual-Half; opt-in = TF32 fast path.
        if (fp32Mode == kFp32ModeTf32) {
            if (allAlign16 && !transLeft && !transRight &&
                (M % 128u) == 0u && (N % 64u) == 0u && (K % 32u) == 0u && K >= 32u) {
                kid = kGemmF32Fast_128x64_NN;
            } else {
                kid = kGemmF32Fast_128x64_Gen;
            }
            tileM = 128u;
            tileN = 64u;
        } else {
            if (allAlign16 && !transLeft &&
                (M % 64u) == 0u && (N % 64u) == 0u && (K % 32u) == 0u && K >= 32u) {
                kid = transRight ? kGemmF32Dual_64x64_NT : kGemmF32Dual_64x64_NN;
            } else {
                kid = kGemmF32Dual_64x64_Gen;
            }
            tileM = 64u;
            tileN = 64u;
        }
    }

    // Keep setBuffer:offset: strictly 16-byte aligned so NVMTL never triggers runtime
    // max_buffer_align re-specialization on sub-4-byte matrix origin offsets!
    const uint64_t baseOffA = offA & ~15ull;
    const uint64_t baseOffB = offB & ~15ull;
    const uint64_t baseOffC = offC & ~15ull;
    if (((offA - baseOffA) % elemA) != 0u || ((offB - baseOffB) % elemB) != 0u || ((offC - baseOffC) % elemC) != 0u) {
        return false;
    }

    // Build PSO on commandBuffer.device (which may be MTLDebugDevice under MTL_DEBUG_LAYER=1).
    id<MTLComputePipelineState> pso = gemmPipelineFor(apiDev, kid);
    if (!pso) {
        return false;
    }

    id<NVMTLMPSComputeEncoderProto> enc = nil;
    id<MTLComputeCommandEncoder> ownedEnc = nil;
    if (existingEncoder) {
        enc = static_cast<id<NVMTLMPSComputeEncoderProto>>(existingEncoder);
    } else {
        ownedEnc = [commandBuffer computeCommandEncoder];
        if (!ownedEnc) {
            return false;
        }
        enc = static_cast<id<NVMTLMPSComputeEncoderProto>>(ownedEnc);
    }

    NVMTLGemmParams gp {};
    gp.M = static_cast<uint32_t>(M);
    gp.N = static_cast<uint32_t>(N);
    gp.K = static_cast<uint32_t>(K);
    gp.lda = static_cast<uint32_t>(lda);
    gp.ldb = static_cast<uint32_t>(ldb);
    gp.ldc = static_cast<uint32_t>(ldc);
    gp.strideA = static_cast<uint32_t>(strideA);
    gp.strideB = static_cast<uint32_t>(strideB);
    gp.strideC = static_cast<uint32_t>(strideC);
    gp.alpha = static_cast<float>(alpha);
    gp.beta = static_cast<float>(beta);
    gp.flags = (transLeft ? 1u : 0u) | (transRight ? 2u : 0u) | (aAlign16 ? 4u : 0u) | (bAlign16 ? 8u : 0u);
    gp.elemOffA = static_cast<uint32_t>((offA - baseOffA) / elemA);
    gp.elemOffB = static_cast<uint32_t>((offB - baseOffB) / elemB);
    gp.elemOffC = static_cast<uint32_t>((offC - baseOffC) / elemC);

    const NSUInteger gx = (N + tileN - 1u) / tileN;
    const NSUInteger gy = (M + tileM - 1u) / tileM;
    gp.groupW = (devSm < 80u) ? 4u : 8u;
    [enc setComputePipelineState:pso];
    [enc setBuffer:bufA offset:static_cast<NSUInteger>(baseOffA) atIndex:0u];
    [enc setBuffer:bufB offset:static_cast<NSUInteger>(baseOffB) atIndex:1u];
    [enc setBuffer:bufC offset:static_cast<NSUInteger>(baseOffC) atIndex:2u];
    if (existingEncoder) {
        // Clear any cached buffer binding at slot 3 on MPSComputeEncoder before forwarding setBytes:.
        [enc setBuffer:nil offset:0u atIndex:3u];
    }
    [enc setBytes:&gp length:sizeof(gp) atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, effBatch) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    if (ownedEnc) {
        [ownedEnc endEncoding];
    }

    if (envGemmLogEnabled()) {
        fprintf(stderr, "[NVMTLTensorGemm:%s] %s M=%lu N=%lu K=%lu batch=%lu %c%c alpha=%.2f beta=%.2f\n",
                tag,
                kernelNameForId(kid).UTF8String,
                static_cast<unsigned long>(M),
                static_cast<unsigned long>(N),
                static_cast<unsigned long>(K),
                static_cast<unsigned long>(effBatch),
                transLeft ? 'T' : 'N',
                transRight ? 'T' : 'N',
                alpha,
                beta);
    }
    return true;
}

static bool tryEncodeTensorGemm(id selfObj,
                                id<MTLCommandBuffer> commandBuffer,
                                id leftObj,
                                id rightObj,
                                id resultObj) {
    if (!envGemmEnabled() || !commandBuffer || !leftObj || !rightObj || !resultObj) {
        return false;
    }

    NVMTLTensorGemmConfig *cfg = objc_getAssociatedObject(selfObj, &kGemmConfigAssocKey);
    if (!cfg || cfg->M == 0u || cfg->N == 0u || cfg->K == 0u) {
        return false;
    }

    id<MTLDevice> apiDev = commandBuffer.device;
    id rawDev = nvmtlUnwrapProxy(apiDev);
    if (!rawDev || ![rawDev isKindOfClass:[NVMTLDevice class]]) {
        return false;
    }
    NVMTLDevice *nvDev = static_cast<NVMTLDevice *>(rawDev);
    if (!deviceSupportsMma(nvDev)) {
        return false;
    }

    id<NVMTLMPSMatrixProto> mA = static_cast<id<NVMTLMPSMatrixProto>>(leftObj);
    id<NVMTLMPSMatrixProto> mB = static_cast<id<NVMTLMPSMatrixProto>>(rightObj);
    id<NVMTLMPSMatrixProto> mC = static_cast<id<NVMTLMPSMatrixProto>>(resultObj);
    id<NVMTLMPSMatrixMulProto> mm = static_cast<id<NVMTLMPSMatrixMulProto>>(selfObj);

    const uint32_t dtA = [mA dataType];
    const uint32_t dtB = [mB dataType];
    const uint32_t dtC = [mC dataType];

    // Batch resolution & validation.
    const NSUInteger nA = [mA matrices];
    const NSUInteger nB = [mB matrices];
    const NSUInteger nC = [mC matrices];
    if (nA == 0u || nB == 0u || nC == 0u) {
        return false;
    }
    if ((nA != nC || nB != nC) && (nA > 1u || nB > 1u || nC > 1u)) {
        // Leave broadcast batching to Apple MPS.
        return false;
    }
    const NSUInteger batchStart = [mm batchStart];
    const NSUInteger reqBatch = [mm batchSize];
    if (batchStart >= nC) {
        return false;
    }
    const NSUInteger maxAvail = nC - batchStart;
    const NSUInteger effBatch = (reqBatch == NSUIntegerMax) ? maxAvail : std::min(reqBatch, maxAvail);

    // Origins (MPS convention: origin.x = row, origin.y = column, origin.z = 0).
    const MTLOrigin origA = [mm leftMatrixOrigin];
    const MTLOrigin origB = [mm rightMatrixOrigin];
    const MTLOrigin origC = [mm resultMatrixOrigin];
    if (origA.z != 0u || origB.z != 0u || origC.z != 0u) {
        return false;
    }

    const NSUInteger reqRowsA = cfg->transLeft ? cfg->K : cfg->M;
    const NSUInteger reqColsA = cfg->transLeft ? cfg->M : cfg->K;
    const NSUInteger reqRowsB = cfg->transRight ? cfg->N : cfg->K;
    const NSUInteger reqColsB = cfg->transRight ? cfg->K : cfg->N;
    if (origA.x > [mA rows] || reqRowsA > [mA rows] - origA.x ||
        origA.y > [mA columns] || reqColsA > [mA columns] - origA.y ||
        origB.x > [mB rows] || reqRowsB > [mB rows] - origB.x ||
        origB.y > [mB columns] || reqColsB > [mB columns] - origB.y ||
        origC.x > [mC rows] || cfg->M > [mC rows] - origC.x ||
        origC.y > [mC columns] || cfg->N > [mC columns] - origC.y) {
        return false;
    }

    const NSUInteger elemA = (dtA == kMPSDataTypeFloat16) ? 2u : 4u;
    const NSUInteger elemB = (dtB == kMPSDataTypeFloat16) ? 2u : 4u;
    const NSUInteger elemC = (dtC == kMPSDataTypeFloat16) ? 2u : 4u;
    const NSUInteger rbA = [mA rowBytes];
    const NSUInteger rbB = [mB rowBytes];
    const NSUInteger rbC = [mC rowBytes];
    const NSUInteger mbA = (effBatch > 1u) ? [mA matrixBytes] : 0u;
    const NSUInteger mbB = (effBatch > 1u) ? [mB matrixBytes] : 0u;
    const NSUInteger mbC = (effBatch > 1u) ? [mC matrixBytes] : 0u;

    const __uint128_t offA128 = static_cast<__uint128_t>([mA offset]) +
                                static_cast<__uint128_t>(batchStart) * [mA matrixBytes] +
                                static_cast<__uint128_t>(origA.x) * rbA + static_cast<__uint128_t>(origA.y) * elemA;
    const __uint128_t offB128 = static_cast<__uint128_t>([mB offset]) +
                                static_cast<__uint128_t>(batchStart) * [mB matrixBytes] +
                                static_cast<__uint128_t>(origB.x) * rbB + static_cast<__uint128_t>(origB.y) * elemB;
    const __uint128_t offC128 = static_cast<__uint128_t>([mC offset]) +
                                static_cast<__uint128_t>(batchStart) * [mC matrixBytes] +
                                static_cast<__uint128_t>(origC.x) * rbC + static_cast<__uint128_t>(origC.y) * elemC;
    if (offA128 > UINT64_MAX || offB128 > UINT64_MAX || offC128 > UINT64_MAX) {
        return false;
    }
    const uint64_t offA = static_cast<uint64_t>(offA128);
    const uint64_t offB = static_cast<uint64_t>(offB128);
    const uint64_t offC = static_cast<uint64_t>(offC128);

    return encodeTensorGemmCore(apiDev, commandBuffer, nil, "MPSMatrix",
                                dtA, dtB, dtC,
                                cfg->transLeft, cfg->transRight,
                                cfg->M, cfg->N, cfg->K, effBatch,
                                cfg->alpha, cfg->beta,
                                [mA data], offA, rbA, mbA,
                                [mB data], offB, rbB, mbB,
                                [mC data], offC, rbC, mbC);
}

struct NVNDArrayParsed {
    id<MTLBuffer> buf;
    uint64_t off;
    uint32_t dt;
    NSUInteger dims;
    NSUInteger storLen[16];
    NSUInteger logLen[16];
    NSInteger strideBytes[16];
    BOOL transposed2D;
};

static bool parseNDArray(id obj, id<MTLCommandBuffer> cb, BOOL allowTranspose, NVNDArrayParsed &out) {
    if (!obj) {
        return false;
    }
    id<NVMTLMPSNDArrayProto> arr = static_cast<id<NVMTLMPSNDArrayProto>>(obj);
    if (![arr respondsToSelector:@selector(numberOfDimensions)] ||
        ![arr respondsToSelector:@selector(makeStrideBytesInArray:)] ||
        ![arr respondsToSelector:@selector(buffer)] ||
        ![arr respondsToSelector:@selector(offset)] ||
        ![arr respondsToSelector:@selector(descriptor)]) {
        return false;
    }
    const NSUInteger dims = [arr numberOfDimensions];
    if (dims < 2u || dims > 16u) {
        return false;
    }
    const uint32_t dt = [arr dataType];
    if (dt != kMPSDataTypeFloat16 && dt != kMPSDataTypeFloat32) {
        return false;
    }
    const NSUInteger elemBytes = (dt == kMPSDataTypeFloat16) ? 2u : 4u;
    if ([arr dataTypeSize] != elemBytes) {
        return false;
    }

    // Refuse non-temporary views aliasing an MPSTemporaryNDArray parent so temporary readCount
    // accounting is always delegated to Apple MPS in those exotic cases.
    id parent = [arr parent];
    if (parent) {
        if (sClsTempNDArray && [parent isKindOfClass:sClsTempNDArray] && ![obj isKindOfClass:sClsTempNDArray]) {
            return false;
        }
        id<NVMTLMPSNDArrayProto> pArr = static_cast<id<NVMTLMPSNDArrayProto>>(parent);
        if ([pArr parent] != nil) {
            return false;
        }
    }

    id<NVMTLMPSNDArrayDescProto> desc = [arr descriptor];
    if (!desc) {
        return false;
    }
    const simd_uchar16 ord = [desc dimensionOrder];
    BOOL trans2D = NO;
    if (ord[0] == 0u && ord[1] == 1u) {
        trans2D = NO;
    } else if (allowTranspose && ord[0] == 1u && ord[1] == 0u) {
        trans2D = YES;
    } else {
        return false;
    }
    for (NSUInteger k = 2u; k < dims; ++k) {
        if (ord[k] != k) {
            return false;
        }
    }

    memset(out.strideBytes, 0, sizeof(out.strideBytes));
    [arr makeStrideBytesInArray:out.strideBytes];
    if (out.strideBytes[0] != static_cast<NSInteger>(elemBytes) || out.strideBytes[1] <= 0) {
        return false;
    }

    for (NSUInteger k = 0u; k < 16u; ++k) {
        out.storLen[k] = (k < dims) ? [arr lengthOfDimension:k] : 1u;
    }
    out.logLen[0] = trans2D ? out.storLen[1] : out.storLen[0];
    out.logLen[1] = trans2D ? out.storLen[0] : out.storLen[1];
    for (NSUInteger k = 2u; k < 16u; ++k) {
        out.logLen[k] = out.storLen[k];
    }

    // Verify no deferred partial slice on any dimension.
    for (NSUInteger k = 0u; k < dims; ++k) {
        if (out.storLen[k] == 0u) {
            return false;
        }
        if ([desc lengthOfDimension:k] != out.logLen[k]) {
            return false;
        }
        const struct NVMTLMPSDimSlice sl = [desc sliceRangeForDimension:k];
        if (sl.start != 0u || sl.length != out.logLen[k]) {
            return false;
        }
    }
    if (parent) {
        id<NVMTLMPSNDArrayProto> pArr = static_cast<id<NVMTLMPSNDArrayProto>>(parent);
        if ([pArr numberOfDimensions] != dims || [arr offset] != [pArr offset]) {
            return false;
        }
        NSInteger pSt[16] = {};
        [pArr makeStrideBytesInArray:pSt];
        for (NSUInteger k = 0u; k < dims; ++k) {
            if ([pArr lengthOfDimension:k] != out.storLen[k] || pSt[k] != out.strideBytes[k]) {
                return false;
            }
        }
    }

    if (static_cast<uint64_t>(out.strideBytes[1]) < static_cast<uint64_t>(out.storLen[0]) * elemBytes) {
        return false;
    }

    id<MTLBuffer> buf = [arr buffer];
    if (!buf && [arr respondsToSelector:@selector(dataWithCommandBuffer:)]) {
        buf = [arr dataWithCommandBuffer:cb];
    }
    if (!buf || ![buf conformsToProtocol:@protocol(MTLBuffer)]) {
        return false;
    }

    out.buf = buf;
    out.off = static_cast<uint64_t>([arr offset]);
    out.dt = dt;
    out.dims = dims;
    out.transposed2D = trans2D;
    return true;
}

static bool extractLinearBatchStride(const NVNDArrayParsed &arr,
                                     const NSUInteger dstBatchLen[16],
                                     NSUInteger maxDims,
                                     NSUInteger dstEffBatch,
                                     NSUInteger &outMatrixBytes) {
    if (dstEffBatch <= 1u) {
        outMatrixBytes = 0u;
        return true;
    }
    bool allUnit = true;
    bool allMatch = true;
    for (NSUInteger k = 2u; k < maxDims; ++k) {
        if (arr.logLen[k] != 1u) {
            allUnit = false;
        }
        if (arr.logLen[k] != dstBatchLen[k]) {
            allMatch = false;
        }
    }
    if (allUnit) {
        // Full broadcast across all batch dimensions (e.g. [B, S, K] x [K, N]).
        outMatrixBytes = 0u;
        return true;
    }
    if (!allMatch) {
        // Partial mixed broadcast: leave to Apple MPS.
        return false;
    }

    // Verify all active batch dimensions form a single linear stride.
    bool haveBase = false;
    uint64_t baseStride = 0u;
    uint64_t runningCount = 1u;
    const uint64_t minMatBytes = static_cast<uint64_t>(arr.storLen[1]) * static_cast<uint64_t>(arr.strideBytes[1]);
    for (NSUInteger k = 2u; k < maxDims; ++k) {
        if (arr.logLen[k] <= 1u) {
            continue;
        }
        if (arr.strideBytes[k] <= 0) {
            return false;
        }
        const uint64_t sb = static_cast<uint64_t>(arr.strideBytes[k]);
        if (!haveBase) {
            if (sb < minMatBytes) {
                return false;
            }
            baseStride = sb;
            haveBase = true;
        } else {
            if (sb != baseStride * runningCount) {
                return false;
            }
        }
        runningCount *= arr.logLen[k];
    }
    if (!haveBase || runningCount != dstEffBatch || baseStride > static_cast<uint64_t>(NSUIntegerMax)) {
        return false;
    }
    outMatrixBytes = static_cast<NSUInteger>(baseStride);
    return true;
}

static bool tryEncodeNDArrayGemm(id selfObj,
                                 id mpsEncoder,
                                 id<MTLCommandBuffer> commandBuffer,
                                 NSArray *sourceArrays,
                                 id resultState,
                                 id destinationArray,
                                 id kernelDAGObject) {
    if (!envGemmEnabled() || !sClsNDArrayMatMul || ![selfObj isKindOfClass:sClsNDArrayMatMul]) {
        return false;
    }
    if (!mpsEncoder || !commandBuffer || !sourceArrays || !destinationArray || resultState || kernelDAGObject) {
        return false;
    }
    const NSUInteger srcCount = sourceArrays.count;
    if (srcCount != 2u && srcCount != 3u) {
        return false;
    }

    id<MTLDevice> apiDev = commandBuffer.device;
    id rawDev = nvmtlUnwrapProxy(apiDev);
    if (!rawDev || ![rawDev isKindOfClass:[NVMTLDevice class]]) {
        return false;
    }
    NVMTLDevice *nvDev = static_cast<NVMTLDevice *>(rawDev);
    if (!deviceSupportsMma(nvDev)) {
        return false;
    }

    id<NVMTLMPSNDArrayMatMulProto> mm = static_cast<id<NVMTLMPSNDArrayMatMulProto>>(selfObj);
    const double alpha = [mm alpha];
    const double rawBeta = [mm beta];
    // Per Apple MPSNDArrayMatrixMultiplication spec, beta applies ONLY to the 3rd addend array C.
    const double effBeta = (srcCount == 3u) ? rawBeta : 0.0;

    NVNDArrayParsed pA {}, pB {}, pD {};
    if (!parseNDArray(sourceArrays[0], commandBuffer, YES, pA) ||
        !parseNDArray(sourceArrays[1], commandBuffer, YES, pB) ||
        !parseNDArray(destinationArray, commandBuffer, NO, pD)) {
        return false;
    }

    // If 3rd source (addend C) is present with non-zero beta, only handle in-place C == D.
    if (srcCount == 3u && effBeta != 0.0) {
        NVNDArrayParsed pC {};
        if (!parseNDArray(sourceArrays[2], commandBuffer, NO, pC)) {
            return false;
        }
        if (pC.buf != pD.buf || pC.off != pD.off || pC.dt != pD.dt || pC.dims != pD.dims ||
            pC.strideBytes[1] != pD.strideBytes[1]) {
            return false;
        }
        for (NSUInteger k = 0u; k < pD.dims; ++k) {
            if (pC.logLen[k] != pD.logLen[k] || pC.strideBytes[k] != pD.strideBytes[k]) {
                return false;
            }
        }
    }

    // Logical dimensions: dim0 = columns, dim1 = rows.
    // A: [M, K] -> logLen = [K, M]; B: [K, N] -> logLen = [N, K]; D: [M, N] -> logLen = [N, M].
    const NSUInteger K = pA.logLen[0];
    const NSUInteger M = pA.logLen[1];
    const NSUInteger N = pB.logLen[0];
    if (pB.logLen[1] != K || pD.logLen[0] != N || pD.logLen[1] != M) {
        return false;
    }

    const NSUInteger maxDims = std::max(std::max(pA.dims, pB.dims), pD.dims);
    uint64_t effBatch64 = 1u;
    for (NSUInteger k = 2u; k < maxDims; ++k) {
        if (pD.logLen[k] == 0u || effBatch64 > 65535u) {
            return false;
        }
        effBatch64 *= pD.logLen[k];
    }
    if (effBatch64 == 0u || effBatch64 > 65535u) {
        return false;
    }
    const NSUInteger effBatch = static_cast<NSUInteger>(effBatch64);

    NSUInteger mbA = 0u, mbB = 0u, mbD = 0u;
    if (!extractLinearBatchStride(pD, pD.logLen, maxDims, effBatch, mbD) ||
        !extractLinearBatchStride(pA, pD.logLen, maxDims, effBatch, mbA) ||
        !extractLinearBatchStride(pB, pD.logLen, maxDims, effBatch, mbB)) {
        return false;
    }

    if (!encodeTensorGemmCore(apiDev, commandBuffer, mpsEncoder, "MPSNDArray",
                              pA.dt, pB.dt, pD.dt,
                              pA.transposed2D, pB.transposed2D,
                              M, N, K, effBatch,
                              alpha, effBeta,
                              pA.buf, pA.off, static_cast<NSUInteger>(pA.strideBytes[1]), mbA,
                              pB.buf, pB.off, static_cast<NSUInteger>(pB.strideBytes[1]), mbB,
                              pD.buf, pD.off, static_cast<NSUInteger>(pD.strideBytes[1]), mbD)) {
        return false;
    }

    // Decrement MPSTemporaryNDArray readCount for every temporary source read, matching Apple MPS.
    if (sClsTempNDArray) {
        for (NSUInteger i = 0u; i < srcCount; ++i) {
            id src = sourceArrays[i];
            if ([src isKindOfClass:sClsTempNDArray]) {
                id<NVMTLMPSTempNDArrayProto> tmp = static_cast<id<NVMTLMPSTempNDArrayProto>>(src);
                const NSUInteger rc = [tmp readCount];
                if (rc > 0u) {
                    [tmp setReadCount:rc - 1u];
                }
            }
        }
    }
    return true;
}

static void hookedNDArrayEncode(id self,
                                SEL _cmd,
                                id mpsEncoder,
                                id<MTLCommandBuffer> commandBuffer,
                                NSArray *sourceArrays,
                                id resultState,
                                id destinationArray,
                                id kernelDAGObject) {
    static thread_local bool tInNDArrayEncode = false;
    if (!tInNDArrayEncode) {
        tInNDArrayEncode = true;
        const bool handled = tryEncodeNDArrayGemm(
            self, mpsEncoder, commandBuffer, sourceArrays, resultState, destinationArray, kernelDAGObject);
        tInNDArrayEncode = false;
        if (handled) {
            return;
        }
    }
    OrigNDArrayEncodeIMP orig = sOrigNDArrayEncode.load(std::memory_order_acquire);
    if (orig) {
        orig(self, _cmd, mpsEncoder, commandBuffer, sourceArrays, resultState, destinationArray, kernelDAGObject);
    }
}

static void hookedEncode(id self,
                         SEL _cmd,
                         id<MTLCommandBuffer> commandBuffer,
                         id leftMatrix,
                         id rightMatrix,
                         id resultMatrix) {
    static thread_local bool tInEncode = false;
    if (!tInEncode) {
        tInEncode = true;
        const bool handled = tryEncodeTensorGemm(self, commandBuffer, leftMatrix, rightMatrix, resultMatrix);
        tInEncode = false;
        if (handled) {
            return;
        }
    }
    OrigEncodeIMP orig = sOrigEncode.load(std::memory_order_acquire);
    if (orig) {
        orig(self, _cmd, commandBuffer, leftMatrix, rightMatrix, resultMatrix);
    }
}

template <typename FnPtr>
static bool installMethodHook(Class cls, SEL sel, FnPtr newFn, std::atomic<FnPtr> &origSlot) {
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) {
        return false;
    }
    IMP newImp = reinterpret_cast<IMP>(newFn);
    IMP origImp = method_getImplementation(m);
    if (!origImp || origImp == newImp) {
        return false;
    }
    // Store the original IMP with release ordering before exposing newImp to concurrent callers.
    origSlot.store(reinterpret_cast<FnPtr>(origImp), std::memory_order_release);
    if (!class_addMethod(cls, sel, newImp, method_getTypeEncoding(m))) {
        IMP prevImp = method_setImplementation(m, newImp);
        if (prevImp && prevImp != newImp && prevImp != origImp) {
            origSlot.store(reinterpret_cast<FnPtr>(prevImp), std::memory_order_release);
        }
    }
    return true;
}

static bool tryInstallSwizzleLocked() {
    if (!sInstalledMatrix.load(std::memory_order_acquire)) {
        Class cls = objc_getClass("MPSMatrixMultiplication");
        if (cls) {
            SEL initFullSel = sel_registerName(
                "initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:");
            SEL initSimpleSel = sel_registerName("initWithDevice:resultRows:resultColumns:interiorColumns:");
            SEL copySel = sel_registerName("copyWithZone:device:");
            SEL encodeSel = sel_registerName("encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:");
            if (class_getInstanceMethod(cls, initFullSel) && class_getInstanceMethod(cls, encodeSel)) {
                (void)installMethodHook<OrigInitFullIMP>(cls, initFullSel, hookedInitFull, sOrigInitFull);
                (void)installMethodHook<OrigEncodeIMP>(cls, encodeSel, hookedEncode, sOrigEncode);
                (void)installMethodHook<OrigInitSimpleIMP>(cls, initSimpleSel, hookedInitSimple, sOrigInitSimple);
                (void)installMethodHook<OrigCopyIMP>(cls, copySel, hookedCopyWithZoneDevice, sOrigCopy);
                sInstalledMatrix.store(true, std::memory_order_release);
            }
        }
    }

    if (!sInstalledNDArray.load(std::memory_order_acquire)) {
        Class mkCls = objc_getClass("MPSNDArrayMultiaryKernel");
        Class mmCls = objc_getClass("MPSNDArrayMatrixMultiplication");
        if (mkCls && mmCls) {
            SEL encSel = sel_registerName(
                "encodeToMPSCommandEncoder:commandBuffer:sourceArrays:resultState:destinationArray:kernelDAGObject:");
            if (class_getInstanceMethod(mkCls, encSel)) {
                sClsNDArrayMatMul = mmCls;
                sClsTempNDArray = objc_getClass("MPSTemporaryNDArray");
                (void)installMethodHook<OrigNDArrayEncodeIMP>(mkCls, encSel, hookedNDArrayEncode, sOrigNDArrayEncode);
                sInstalledNDArray.store(true, std::memory_order_release);
            }
        }
    }

    return sInstalledMatrix.load(std::memory_order_acquire) && sInstalledNDArray.load(std::memory_order_acquire);
}

static void onDyldImageAdded(const struct mach_header *mh, intptr_t vmaddr_slide) {
    (void)mh;
    (void)vmaddr_slide;
    if (sInstalledMatrix.load(std::memory_order_acquire) && sInstalledNDArray.load(std::memory_order_acquire)) {
        return;
    }
    // Defer ObjC runtime lookup/swizzling off the dyld callback to avoid dyld <-> sInstallMu/runtimeLock deadlocks.
    if (!sInstallDispatchPending.exchange(true, std::memory_order_acq_rel)) {
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            sInstallDispatchPending.store(false, std::memory_order_release);
            if (sInstalledMatrix.load(std::memory_order_acquire) &&
                sInstalledNDArray.load(std::memory_order_acquire)) {
                return;
            }
            std::lock_guard<std::mutex> g(sInstallMu);
            tryInstallSwizzleLocked();
        });
    }
}

} // namespace

void NVMTLTensorGemmEnsureInstalled(void) {
    if (!envGemmEnabled() ||
        (sInstalledMatrix.load(std::memory_order_acquire) && sInstalledNDArray.load(std::memory_order_acquire))) {
        return;
    }
    {
        std::lock_guard<std::mutex> g(sInstallMu);
        if (tryInstallSwizzleLocked()) {
            return;
        }
    }
    if (!sDyldHooked.exchange(true, std::memory_order_acq_rel)) {
        _dyld_register_func_for_add_image(onDyldImageAdded);
    }
}
