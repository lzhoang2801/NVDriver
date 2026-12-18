//
// NVMTLTensorConv.metal
// NVMTLDriver
//
// Self-verified, hardware-timed vectorized FP32, depthwise 2D, and Tensor Core
// (HMMA.1688/16816) conv2d kernels for Apple MPS compute dispatches.
//

#include <metal_stdlib>
#ifndef NVCONV_HAS_MMA
#define NVCONV_HAS_MMA 1
#endif
#if NVCONV_HAS_MMA
#include <metal_simdgroup_matrix>
#endif
using namespace metal;

static inline __attribute__((always_inline)) float4 nvc_epilogue4(
    float4 v, device const float *src, device const float *bias,
    device const float *res, constant uint *kp, uint ep,
    uint co, uint cin, uint ox, uint oy, uint n, uint sw, uint sh,
    uint sW, uint sH, uint sN)
{
    const float4 bv = bias ? *((device const float4 *)(bias + co)) : float4(0.0f);
    if (ep == 4u) {
        v = select(v * bv, v, v > 0.0f);
    } else {
        v += bv;
        if (ep == 1u || ep == 5u) v = max(v, 0.0f);
        else if (ep == 2u) v = clamp(v, 0.0f, 6.0f);
        else if (ep == 3u) v = 1.0f / (1.0f + exp(-v));
    }
    if ((ep == 5u || ep == 6u) && co + 3u < cin && ox < sw && oy < sh)
        v += *((device const float4 *)(src + co + ox * sW + oy * sH + n * sN));
    if (res) {
        const uint rC = kp[68], rb = ox * kp[69] + oy * kp[70] + n * kp[71];
        v += float4(res[(co + 0u) * rC + rb], res[(co + 1u) * rC + rb],
                    res[(co + 2u) * rC + rb], res[(co + 3u) * rC + rb]);
    }
    return v;
}

static inline __attribute__((always_inline)) void nvc_store4(
    device float *dst, float4 v, uint co, uint ox, uint oy, uint n,
    uint oC, uint oW, uint oH, uint oN, uint shuf, uint shC)
{
    if (shuf > 1u) {
        if ((shC & 3u) == 0u && ((oW | oH | oN) & 3u) == 0u) {
            const uint q = co / shC, c = co % shC;
            *((device float4 *)(dst + c + (ox * shuf + q % shuf) * oW + (oy * shuf + q / shuf) * oH + n * oN)) = v;
        } else {
            for (uint j = 0; j < 4u; j++) {
                const uint q = (co + j) / shC, c = (co + j) % shC;
                dst[c * oC + (ox * shuf + q % shuf) * oW + (oy * shuf + q / shuf) * oH + n * oN] = v[j];
            }
        }
    } else {
        *((device float4 *)(dst + co + ox * oW + oy * oH + n * oN)) = v;
    }
}

#if NVCONV_HAS_MMA
// Exact FP32 -> (hi, lo * 2048) dual-FP16 split immune to -ffast-math folding `fv - float4(half4(fv)) -> 0`.
// Requires finite inputs within half range (|fv| < 65520); larger magnitudes overflow half4.
static inline __attribute__((always_inline)) void nvc_split_f32_dual4(float4 fv, thread half4 &hv, thread half4 &lv)
{
    const float4 norm_hi = as_type<float4>((as_type<uint4>(fv) + 0x00001000u) & 0xFFFFE000u);
    const float4 sub_hi = rint(fv * 16777216.0f) * 5.9604644775390625e-8f;
    const float4 hi_f = select(sub_hi, norm_hi, abs(fv) >= float4(6.103515625e-5f));
    hv = half4(hi_f);
    lv = half4((fv - hi_f) * 2048.0f);
}

// M16-paired, K16-chained HMMA loop matching nvair_opt_fuse_hmma_m16 + nvair_opt_fuse_hmma_k16.
// WM_TILES must be even so every pair of 8x8 A tiles fuses into a full M16N8K16 Tensor Core op.
#define NVC_HMMA_LOOP(WM_TILES, WN_TILES, srcAs, srcBs, SA, SB) \
    do { \
        _Pragma("unroll") \
        for (uint ks = 0u; ks < 32u; ks += 16u) { \
            simdgroup_half8x8 A0[WM_TILES], A1[WM_TILES]; \
            _Pragma("unroll") \
            for (uint i = 0u; i < WM_TILES; ++i) { \
                simdgroup_load(A0[i], (srcAs) + (wm + i * 8u) * (SA) + ks, (SA)); \
                simdgroup_load(A1[i], (srcAs) + (wm + i * 8u) * (SA) + ks + 8u, (SA)); \
            } \
            _Pragma("unroll") \
            for (uint j = 0u; j < WN_TILES; ++j) { \
                simdgroup_half8x8 B0, B1; \
                simdgroup_load(B0, (srcBs) + ks * (SB) + (wn + j * 8u), (SB)); \
                simdgroup_load(B1, (srcBs) + (ks + 8u) * (SB) + (wn + j * 8u), (SB)); \
                _Pragma("unroll") \
                for (uint i = 0u; i < WM_TILES; i += 2u) { \
                    simdgroup_multiply_accumulate(acc[i][j],      A0[i],      B0, acc[i][j]); \
                    simdgroup_multiply_accumulate(acc[i + 1u][j], A0[i + 1u], B0, acc[i + 1u][j]); \
                    simdgroup_multiply_accumulate(acc[i][j],      A1[i],      B1, acc[i][j]); \
                    simdgroup_multiply_accumulate(acc[i + 1u][j], A1[i + 1u], B1, acc[i + 1u][j]); \
                } \
            } \
        } \
    } while (0)

#define NVC_LD_A(OK, BX, BY, NN, CI, IX, IY) \
    (((OK) && uint((BX) + int((IX) * dilx)) < sw && uint((BY) + int((IY) * dily)) < sh) \
         ? half4(*((device const float4 *)(src + (CI) + a_k4 + uint((BX) + int((IX) * dilx)) * sW + \
                                           uint((BY) + int((IY) * dily)) * sH + (NN) * sN))) \
         : half4(0.0h))
#endif

kernel void nvconv_cmp_tol(device const float *a [[buffer(5)]], device const float *b [[buffer(6)]],
                           device atomic_uint *bad [[buffer(7)]], constant uint &n [[buffer(8)]],
                           constant float2 &tol [[buffer(9)]],
                           uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    uint m = 0u;
    if (gid < n) {
        const float x = a[gid], y = b[gid];
        m = (isfinite(x) && isfinite(y) && fabs(x - y) <= tol.x * fabs(x) + tol.y) ? 0u : 1u;
    }
    const uint s = simd_sum(m);
    if (lane == 0u && s && atomic_load_explicit(bad, memory_order_relaxed) < 4096u)
        atomic_fetch_add_explicit(bad, s, memory_order_relaxed);
}

kernel void nvconv_copy_span(device const float *src [[buffer(5)]], device float *dst [[buffer(6)]],
                             constant uint &n [[buffer(8)]], uint gid [[thread_position_in_grid]])
{
    if (gid < n) dst[gid] = src[gid];
}

// Shifts a bias/param vector by alternating +/-1000 (or uniform delta when n == 1) into a scratch
// buffer to mathematically disambiguate tied epilogues (e.g. ReLU vs ReLU6 vs linear vs sigmoid).
kernel void nvconv_shift_bias(device const float *src [[buffer(5)]], device float *dst [[buffer(6)]],
                              constant uint &n [[buffer(8)]], constant float &delta [[buffer(9)]],
                              uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        const float d = (n >= 2u) ? ((gid & 1u) ? 1000.0f : -1000.0f) : delta;
        dst[gid] = src[gid] + d;
    }
}

// =============================================================================
// Strict FP32 kernels: bv128, bv64, k1_fp32, s64v32 (dual-FP16 HMMA), c4k1, c4in, dw
// =============================================================================

static inline __attribute__((always_inline)) void nvconv_bv128_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid,
    threadgroup float (*As)[132], threadgroup float (*Bs)[132])
{
    constexpr uint BM = 128u, BN = 128u, BK = 16u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 3u) * 4u, a_m0 = lid >> 2u;
    uint am_n[2]; int am_bx[2], am_by[2]; bool am_ok[2];
    #pragma unroll
    for (uint i = 0; i < 2u; i++) {
        const uint am = m0 + a_m0 + 64u * i;
        am_ok[i] = am < M;
        const uint aox = am % dw, at2 = am / dw, aoy = at2 % dh;
        am_n[i] = at2 / dh; am_bx[i] = int(aox * strx) + offx; am_by[i] = int(aoy * stry) + offy;
    }
    const uint b_k0 = lid >> 5u, b_n4 = (lid & 31u) * 4u;
    const uint tx = lid & 15u, ty = lid >> 4u;
    const uint coB = n0 + b_n4;
    const bool cokB = coB < N;
    float4 acc0[8], acc1[8];
    #pragma unroll
    for (uint i = 0; i < 8u; i++) { acc0[i] = float4(0.0f); acc1[i] = float4(0.0f); }
    for (uint iy = 0; iy < kh; ++iy) {
        const uint wy = coB + iy * wKh;
        for (uint ix = 0; ix < kw; ++ix) {
            const uint wb = wy + ix * wKw + b_k0 * wCi;
            uint sb[2]; bool sok[2];
            #pragma unroll
            for (uint i = 0; i < 2u; ++i) {
                const int x = am_bx[i] + int(ix * dilx), y = am_by[i] + int(iy * dily);
                sok[i] = am_ok[i] && uint(x) < sw && uint(y) < sh;
                sb[i] = sok[i] ? (a_k4 + uint(x) * sW + uint(y) * sH + am_n[i] * sN) : 0u;
            }
            for (uint ci0 = 0; ci0 < cin; ci0 += BK) {
                #pragma unroll
                for (uint i = 0; i < 2u; i++) {
                    const float4 v = sok[i] ? *((device const float4 *)(src + sb[i] + ci0)) : float4(0.0f);
                    const uint r = a_m0 + 64u * i;
                    As[a_k4 + 0u][r] = v.x; As[a_k4 + 1u][r] = v.y; As[a_k4 + 2u][r] = v.z; As[a_k4 + 3u][r] = v.w;
                }
                #pragma unroll
                for (uint j = 0; j < 2u; j++) {
                    *((threadgroup float4 *)(&Bs[b_k0 + 8u * j][b_n4])) =
                        cokB ? *((device const float4 *)(wts + wb + (ci0 + 8u * j) * wCi)) : float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0; kk < BK; kk++) {
                    const float4 a0 = *((threadgroup float4 *)(&As[kk][ty * 8u]));
                    const float4 a1 = *((threadgroup float4 *)(&As[kk][ty * 8u + 4u]));
                    const float4 b0 = *((threadgroup float4 *)(&Bs[kk][tx * 4u]));
                    const float4 b1 = *((threadgroup float4 *)(&Bs[kk][tx * 4u + 64u]));
                    acc0[0] = fma(a0.x, b0, acc0[0]); acc1[0] = fma(a0.x, b1, acc1[0]);
                    acc0[1] = fma(a0.y, b0, acc0[1]); acc1[1] = fma(a0.y, b1, acc1[1]);
                    acc0[2] = fma(a0.z, b0, acc0[2]); acc1[2] = fma(a0.z, b1, acc1[2]);
                    acc0[3] = fma(a0.w, b0, acc0[3]); acc1[3] = fma(a0.w, b1, acc1[3]);
                    acc0[4] = fma(a1.x, b0, acc0[4]); acc1[4] = fma(a1.x, b1, acc1[4]);
                    acc0[5] = fma(a1.y, b0, acc0[5]); acc1[5] = fma(a1.y, b1, acc1[5]);
                    acc0[6] = fma(a1.z, b0, acc0[6]); acc1[6] = fma(a1.z, b1, acc1[6]);
                    acc0[7] = fma(a1.w, b0, acc0[7]); acc1[7] = fma(a1.w, b1, acc1[7]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    const uint co0 = n0 + tx * 4u, co1 = co0 + 64u;
    for (uint i = 0; i < 8u; i++) {
        const uint m = m0 + ty * 8u + i;
        if (m >= M) continue;
        const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
        if (co0 < N) nvc_store4(dst, nvc_epilogue4(acc0[i], src, bias, res, kp, ep, co0, cin, ox, oy, n, sw, sh, sW, sH, sN), co0, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        if (co1 < N) nvc_store4(dst, nvc_epilogue4(acc1[i], src, bias, res, kp, ep, co1, cin, ox, oy, n, sw, sh, sW, sH, sN), co1, ox, oy, n, oC, oW, oH, oN, shuf, shC);
    }
}

static inline __attribute__((always_inline)) void nvconv_bv64_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid,
    threadgroup float (*As)[68], threadgroup float (*Bs)[68])
{
    constexpr uint BM = 64u, BN = 64u, BK = 16u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const bool fast16 = (cin & 15u) == 0u;
    const uint a_k4 = (lid & 3u) * 4u, a_m0 = lid >> 2u;
    uint am_n[2]; int am_bx[2], am_by[2]; bool am_ok[2];
    #pragma unroll
    for (uint i = 0; i < 2u; i++) {
        const uint am = m0 + a_m0 + 32u * i;
        am_ok[i] = am < M;
        const uint aox = am % dw, at2 = am / dw, aoy = at2 % dh;
        am_n[i] = at2 / dh; am_bx[i] = int(aox * strx) + offx; am_by[i] = int(aoy * stry) + offy;
    }
    const uint b_k0 = lid >> 4u, b_n4 = (lid & 15u) * 4u;
    const uint tx = lid & 7u, ty = lid >> 3u;
    const uint coB = n0 + b_n4;
    const bool cokB = coB < N;
    float4 acc0[4], acc1[4];
    #pragma unroll
    for (uint i = 0; i < 4u; i++) { acc0[i] = float4(0.0f); acc1[i] = float4(0.0f); }
    for (uint k0 = 0; k0 < K; k0 += BK) {
        const uint kA = k0 + a_k4;
        uint aci = 0u, aix = 0u, aiy = 0u;
        const bool aok = kA < K;
        if (aok) {
            if (fast16) { aci = (k0 % cin) + a_k4; const uint tt = k0 / cin; aix = tt % kw; aiy = tt / kw; }
            else if (kw == 1u && kh == 1u) { aci = kA; }
            else { aci = kA % cin; const uint tt = kA / cin; aix = tt % kw; aiy = tt / kw; }
        }
        #pragma unroll
        for (uint i = 0; i < 2u; i++) {
            float4 v = float4(0.0f);
            if (aok && am_ok[i]) {
                const int x = am_bx[i] + int(aix * dilx), y = am_by[i] + int(aiy * dily);
                if (uint(x) < sw && uint(y) < sh)
                    v = *((device const float4 *)(src + aci + uint(x) * sW + uint(y) * sH + am_n[i] * sN));
            }
            const uint r = a_m0 + 32u * i;
            As[a_k4 + 0u][r] = v.x; As[a_k4 + 1u][r] = v.y; As[a_k4 + 2u][r] = v.z; As[a_k4 + 3u][r] = v.w;
        }
        #pragma unroll
        for (uint j = 0; j < 2u; j++) {
            const uint kk = b_k0 + 8u * j, kB = k0 + kk;
            float4 bv = float4(0.0f);
            if (kB < K && cokB) {
                uint bci, bix = 0u, biy = 0u;
                if (fast16) { bci = (k0 % cin) + kk; const uint tt = k0 / cin; bix = tt % kw; biy = tt / kw; }
                else if (kw == 1u && kh == 1u) { bci = kB; }
                else { bci = kB % cin; const uint tt = kB / cin; bix = tt % kw; biy = tt / kw; }
                bv = *((device const float4 *)(wts + coB + bci * wCi + bix * wKw + biy * wKh));
            }
            *((threadgroup float4 *)(&Bs[kk][b_n4])) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kkN = min(BK, K - k0);
        for (uint kk = 0; kk < kkN; kk++) {
            const float4 a0 = *((threadgroup float4 *)(&As[kk][ty * 4u]));
            const float4 b0 = *((threadgroup float4 *)(&Bs[kk][tx * 4u]));
            const float4 b1 = *((threadgroup float4 *)(&Bs[kk][tx * 4u + 32u]));
            acc0[0] = fma(a0.x, b0, acc0[0]); acc1[0] = fma(a0.x, b1, acc1[0]);
            acc0[1] = fma(a0.y, b0, acc0[1]); acc1[1] = fma(a0.y, b1, acc1[1]);
            acc0[2] = fma(a0.z, b0, acc0[2]); acc1[2] = fma(a0.z, b1, acc1[2]);
            acc0[3] = fma(a0.w, b0, acc0[3]); acc1[3] = fma(a0.w, b1, acc1[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint co0 = n0 + tx * 4u, co1 = co0 + 32u;
    for (uint i = 0; i < 4u; i++) {
        const uint m = m0 + ty * 4u + i;
        if (m >= M) continue;
        const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
        if (co0 < N) nvc_store4(dst, nvc_epilogue4(acc0[i], src, bias, res, kp, ep, co0, cin, ox, oy, n, sw, sh, sW, sH, sN), co0, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        if (co1 < N) nvc_store4(dst, nvc_epilogue4(acc1[i], src, bias, res, kp, ep, co1, cin, ox, oy, n, sw, sh, sW, sH, sN), co1, ox, oy, n, oC, oW, oH, oN, shuf, shC);
    }
}

// Narrow-tile strict FP32 k1x1 (BM=64, BN=32, BK=16, 128 threads): avoids wasting 50-75% of BN=64 on small cout.
static inline __attribute__((always_inline)) void nvconv_k1_fp32_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid,
    threadgroup float (*As)[68], threadgroup float (*Bs)[36])
{
    const uint cin = cp[32], cout = cp[33], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47];
    const uint sW = kp[9], sH = kp[10], sN = kp[11], wCi = kp[29];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint tx = lid & 7u, ty = lid >> 3u;
    const uint m0 = tgp.x * 64u, n0 = tgp.y * 32u;
    const uint a_k4 = (lid & 3u) * 4u, a_m0 = lid >> 2u;
    const uint b_k0 = lid >> 3u, b_n4 = (lid & 7u) * 4u;
    const bool flatSrc = (strx == 1u && stry == 1u && offx == 0 && offy == 0 && sw == dw && sh == dh &&
                          sH == sW * sw && (batch == 1u || sN == sH * sh));
    uint amBase[2]; bool amOk[2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint am = m0 + a_m0 + i * 32u;
        amOk[i] = am < M;
        if (flatSrc) {
            amBase[i] = am * sW;
        } else if (amOk[i]) {
            const uint aox = am % dw, t2 = am / dw, aoy = t2 % dh, an = t2 / dh;
            const int x = int(aox * strx) + offx, y = int(aoy * stry) + offy;
            amOk[i] = (uint(x) < sw && uint(y) < sh);
            amBase[i] = amOk[i] ? (uint(x) * sW + uint(y) * sH + an * sN) : 0u;
        } else {
            amBase[i] = 0u;
        }
    }
    const uint bco = n0 + b_n4;
    const bool bcok = bco < cout;
    float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    for (uint k0 = 0; k0 < cin; k0 += 16u) {
        const bool aok = (k0 + a_k4) < cin;
        #pragma unroll
        for (uint i = 0; i < 2u; ++i) {
            const float4 v = (aok && amOk[i]) ? *((device const float4 *)(src + amBase[i] + k0 + a_k4)) : float4(0.0f);
            const uint r = a_m0 + i * 32u;
            As[a_k4 + 0u][r] = v.x; As[a_k4 + 1u][r] = v.y; As[a_k4 + 2u][r] = v.z; As[a_k4 + 3u][r] = v.w;
        }
        *((threadgroup float4 *)(&Bs[b_k0][b_n4])) =
            (bcok && (k0 + b_k0) < cin) ? *((device const float4 *)(wts + bco + (k0 + b_k0) * wCi)) : float4(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kkN = min(16u, cin - k0);
        for (uint kk = 0; kk < kkN; ++kk) {
            const float4 a = *((threadgroup float4 *)(&As[kk][ty * 4u]));
            const float4 b = *((threadgroup float4 *)(&Bs[kk][tx * 4u]));
            acc[0] = fma(a.x, b, acc[0]); acc[1] = fma(a.y, b, acc[1]);
            acc[2] = fma(a.z, b, acc[2]); acc[3] = fma(a.w, b, acc[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint co = n0 + tx * 4u;
    if (co >= cout) return;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        const uint m = m0 + ty * 4u + i;
        if (m >= M) continue;
        const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
        nvc_store4(dst, nvc_epilogue4(acc[i], src, bias, res, kp, ep, co, cin, ox, oy, n, sw, sh, sW, sH, sN), co, ox, oy, n, oC, oW, oH, oN, shuf, shC);
    }
}

#if NVCONV_HAS_MMA
// Strict FP32 dual-FP16 Tensor Core kernel (BM=64, BN=32, BK=32, 256 threads = 4x2 warps of 16x16).
// Aliases Cs/CsLo over Ah/Al (saves 9 KiB shared memory) and uses full M16N8K16 fusion.
static inline __attribute__((always_inline)) void nvconv_s64v32_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *Ah, threadgroup half *Al, threadgroup half *Bh, threadgroup half *Bl)
{
    constexpr uint BM = 64u, BN = 32u, BK = 32u, SA = 40u, SB = 40u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const bool fast32 = (cin & 31u) == 0u;
    const bool isK1 = (kw == 1u && kh == 1u);
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k = lid >> 3u, b_n4 = (lid & 7u) * 4u;
    uint am_n[2]; int am_bx[2], am_by[2]; bool am_ok[2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint am = m0 + a_m0 + 32u * i;
        am_ok[i] = am < M;
        const uint aox = am % dw, at2 = am / dw, aoy = at2 % dh;
        am_n[i] = at2 / dh; am_bx[i] = int(aox * strx) + offx; am_by[i] = int(aoy * stry) + offy;
    }
    const uint coB = n0 + b_n4;
    const bool cokB = coB < N;
    const uint wm = (sg >> 1u) * 16u, wn = (sg & 1u) * 16u;
    simdgroup_float8x8 accHi[2][2], accLo[2][2];
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi)
        #pragma unroll
        for (uint ni = 0; ni < 2u; ++ni) {
            accHi[mi][ni] = simdgroup_float8x8(0.0f);
            accLo[mi][ni] = simdgroup_float8x8(0.0f);
        }

    uint fci = 0u, fix = 0u, fiy = 0u;
    for (uint k0 = 0; k0 < K; k0 += BK) {
        uint aci = 0u, aix = 0u, aiy = 0u;
        const uint kA = k0 + a_k4;
        const bool aok = fast32 || (kA < K);
        if (fast32) { aci = fci + a_k4; aix = fix; aiy = fiy; }
        else if (aok) {
            if (isK1) { aci = kA; }
            else { aci = kA % cin; const uint t = kA / cin; aix = t % kw; aiy = t / kw; }
        }
        #pragma unroll
        for (uint i = 0; i < 2u; ++i) {
            float4 fv = float4(0.0f);
            if (aok && am_ok[i]) {
                const int x = am_bx[i] + int(aix * dilx), y = am_by[i] + int(aiy * dily);
                if (uint(x) < sw && uint(y) < sh)
                    fv = *((device const float4 *)(src + aci + uint(x) * sW + uint(y) * sH + am_n[i] * sN));
            }
            half4 hh, hl; nvc_split_f32_dual4(fv, hh, hl);
            *((threadgroup half4 *)(Ah + (a_m0 + 32u * i) * SA + a_k4)) = hh;
            *((threadgroup half4 *)(Al + (a_m0 + 32u * i) * SA + a_k4)) = hl;
        }
        float4 bfv = float4(0.0f);
        const uint kB = k0 + b_k;
        if (cokB && (fast32 || kB < K)) {
            uint bci, bix = 0u, biy = 0u;
            if (fast32) { bci = fci + b_k; bix = fix; biy = fiy; }
            else if (isK1) { bci = kB; }
            else { bci = kB % cin; const uint t = kB / cin; bix = t % kw; biy = t / kw; }
            bfv = *((device const float4 *)(wts + coB + bci * wCi + bix * wKw + biy * wKh));
        }
        half4 bhh, bhl; nvc_split_f32_dual4(bfv, bhh, bhl);
        *((threadgroup half4 *)(Bh + b_k * SB + b_n4)) = bhh;
        *((threadgroup half4 *)(Bl + b_k * SB + b_n4)) = bhl;
        if (fast32) {
            fci += BK;
            if (fci == cin) { fci = 0u; if (++fix == kw) { fix = 0u; ++fiy; } }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0; ks < BK; ks += 16u) {
            simdgroup_half8x8 ah00, ah01, ah10, ah11, al00, al01, al10, al11;
            simdgroup_load(ah00, Ah + (wm + 0u) * SA + ks, SA);
            simdgroup_load(ah01, Ah + (wm + 0u) * SA + ks + 8u, SA);
            simdgroup_load(ah10, Ah + (wm + 8u) * SA + ks, SA);
            simdgroup_load(ah11, Ah + (wm + 8u) * SA + ks + 8u, SA);
            simdgroup_load(al00, Al + (wm + 0u) * SA + ks, SA);
            simdgroup_load(al01, Al + (wm + 0u) * SA + ks + 8u, SA);
            simdgroup_load(al10, Al + (wm + 8u) * SA + ks, SA);
            simdgroup_load(al11, Al + (wm + 8u) * SA + ks + 8u, SA);
            #pragma unroll
            for (uint ni = 0; ni < 2u; ++ni) {
                simdgroup_half8x8 bh0, bh1, bl0, bl1;
                simdgroup_load(bh0, Bh + ks * SB + wn + ni * 8u, SB);
                simdgroup_load(bh1, Bh + (ks + 8u) * SB + wn + ni * 8u, SB);
                simdgroup_load(bl0, Bl + ks * SB + wn + ni * 8u, SB);
                simdgroup_load(bl1, Bl + (ks + 8u) * SB + wn + ni * 8u, SB);
                simdgroup_multiply_accumulate(accHi[0][ni], ah00, bh0, accHi[0][ni]);
                simdgroup_multiply_accumulate(accHi[1][ni], ah10, bh0, accHi[1][ni]);
                simdgroup_multiply_accumulate(accHi[0][ni], ah01, bh1, accHi[0][ni]);
                simdgroup_multiply_accumulate(accHi[1][ni], ah11, bh1, accHi[1][ni]);
                simdgroup_multiply_accumulate(accLo[0][ni], al00, bh0, accLo[0][ni]);
                simdgroup_multiply_accumulate(accLo[1][ni], al10, bh0, accLo[1][ni]);
                simdgroup_multiply_accumulate(accLo[0][ni], al01, bh1, accLo[0][ni]);
                simdgroup_multiply_accumulate(accLo[1][ni], al11, bh1, accLo[1][ni]);
                simdgroup_multiply_accumulate(accLo[0][ni], ah00, bl0, accLo[0][ni]);
                simdgroup_multiply_accumulate(accLo[1][ni], ah10, bl0, accLo[1][ni]);
                simdgroup_multiply_accumulate(accLo[0][ni], ah01, bl1, accLo[0][ni]);
                simdgroup_multiply_accumulate(accLo[1][ni], ah11, bl1, accLo[1][ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(Ah);
    threadgroup float *CsLo = reinterpret_cast<threadgroup float *>(Al);
    const uint lane = lid & 31u, wBase = sg * 128u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u;
    const uint co = n0 + wn + stCol;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        simdgroup_store(accHi[mi][0], Cs + wBase + 0u, 16u);
        simdgroup_store(accHi[mi][1], Cs + wBase + 8u, 16u);
        simdgroup_store(accLo[mi][0], CsLo + wBase + 0u, 16u);
        simdgroup_store(accLo[mi][1], CsLo + wBase + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (m < M && co < N) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            float4 v = *((threadgroup float4 *)(Cs + wBase + stRow * 16u + stCol)) +
                       *((threadgroup float4 *)(CsLo + wBase + stRow * 16u + stCol)) * (1.0f / 2048.0f);
            nvc_store4(dst, nvc_epilogue4(v, src, bias, res, kp, ep, co, cin, ox, oy, n, sw, sh, sW, sH, sN), co, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

// Strict FP32 k1x1 kernel for cout <= 4 (e.g. final RGB head).
static inline __attribute__((always_inline)) void nvconv_c4k1_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid)
{
    const uint cin = cp[32], cout = cp[33], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const uint strx = cp[46], stry = cp[47];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint sW = kp[9], sH = kp[10], sN = kp[11], wCi = kp[29];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, ep = epi & 0xffu;
    const uint ci4 = cin >> 2u;
    const uint lane8 = lid & 7u, pix = lid >> 3u;
    const uint m = tgp.x * 32u + pix;
    const bool mok = m < M;
    const uint ox = mok ? (m % dw) : 0u;
    const uint t2 = mok ? (m / dw) : 0u;
    const uint oy = t2 % dh, n = t2 / dh;
    const int x = int(ox * strx) + offx, y = int(oy * stry) + offy;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (mok && uint(x) < sw && uint(y) < sh) {
        device const float4 *sp = (device const float4 *)(src + uint(x) * sW + uint(y) * sH + n * sN);
        for (uint k = lane8; k < ci4; k += 8u) {
            const float4 sv = sp[k];
            const uint c0 = k * 4u;
            a0 += dot(sv, float4(wts[0u + c0 * wCi], wts[0u + (c0 + 1u) * wCi], wts[0u + (c0 + 2u) * wCi], wts[0u + (c0 + 3u) * wCi]));
            if (cout > 1u) a1 += dot(sv, float4(wts[1u + c0 * wCi], wts[1u + (c0 + 1u) * wCi], wts[1u + (c0 + 2u) * wCi], wts[1u + (c0 + 3u) * wCi]));
            if (cout > 2u) a2 += dot(sv, float4(wts[2u + c0 * wCi], wts[2u + (c0 + 1u) * wCi], wts[2u + (c0 + 2u) * wCi], wts[2u + (c0 + 3u) * wCi]));
            if (cout > 3u) a3 += dot(sv, float4(wts[3u + c0 * wCi], wts[3u + (c0 + 1u) * wCi], wts[3u + (c0 + 2u) * wCi], wts[3u + (c0 + 3u) * wCi]));
        }
    }
    a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 2); a0 += simd_shuffle_xor(a0, 1);
    a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 2); a1 += simd_shuffle_xor(a1, 1);
    a2 += simd_shuffle_xor(a2, 4); a2 += simd_shuffle_xor(a2, 2); a2 += simd_shuffle_xor(a2, 1);
    a3 += simd_shuffle_xor(a3, 4); a3 += simd_shuffle_xor(a3, 2); a3 += simd_shuffle_xor(a3, 1);
    if (mok && lane8 == 0u) {
        float acc[4] = { a0, a1, a2, a3 };
        const uint ob = ox * oW + oy * oH + n * oN;
        for (uint co = 0; co < cout; co++) {
            float v = acc[co];
            const float b = bias ? bias[co] : 0.0f;
            if (ep == 4u) v = v > 0.0f ? v : v * b;
            else {
                v += b;
                if (ep == 1u || ep == 5u) v = max(v, 0.0f);
                else if (ep == 2u) v = clamp(v, 0.0f, 6.0f);
                else if (ep == 3u) v = 1.0f / (1.0f + exp(-v));
            }
            if ((ep == 5u || ep == 6u) && co < cin && ox < sw && oy < sh)
                v += src[co + ox * sW + oy * sH + n * sN];
            if (res) v += res[co * kp[68] + ox * kp[69] + oy * kp[70] + n * kp[71]];
            dst[co * oC + ob] = v;
        }
    }
}

// Strict FP32 direct kernel for cin <= 4, cout % 4 == 0 (e.g. initial RGB input stems).
// 128 threads = 8 (32 cout) x 16 pixels x 4 pixels/thread = BM=64, BN=32.
static inline __attribute__((always_inline)) void nvconv_c4in_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid)
{
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint tx = lid & 7u, ty = lid >> 3u;
    const uint co = tgp.y * 32u + tx * 4u;
    if (co >= cout) return;

    uint ox[4], oy[4], nn[4]; int bx[4], by[4]; bool ok[4]; float4 acc[4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        const uint m = tgp.x * 64u + ty + i * 16u;
        ok[i] = m < M;
        const uint mm = ok[i] ? m : 0u;
        ox[i] = mm % dw;
        const uint t2 = mm / dw;
        oy[i] = t2 % dh; nn[i] = t2 / dh;
        bx[i] = int(ox[i] * strx) + offx;
        by[i] = int(oy[i] * stry) + offy;
        acc[i] = float4(0.0f);
    }
    if (kw == 3u && kh == 3u && cin == 3u) {
        #pragma unroll
        for (uint ky = 0; ky < 3u; ++ky) {
            const uint wy = co + ky * wKh;
            #pragma unroll
            for (uint kx = 0; kx < 3u; ++kx) {
                const uint wb = wy + kx * wKw;
                const float4 w0 = *((device const float4 *)(wts + wb));
                const float4 w1 = *((device const float4 *)(wts + wb + wCi));
                const float4 w2 = *((device const float4 *)(wts + wb + 2u * wCi));
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) {
                    const int x = bx[i] + int(kx * dilx), y = by[i] + int(ky * dily);
                    if (ok[i] && uint(x) < sw && uint(y) < sh) {
                        device const float *sp = src + uint(x) * sW + uint(y) * sH + nn[i] * sN;
                        acc[i] = fma(float4(sp[0]), w0, acc[i]);
                        acc[i] = fma(float4(sp[1]), w1, acc[i]);
                        acc[i] = fma(float4(sp[2]), w2, acc[i]);
                    }
                }
            }
        }
    } else {
        for (uint ky = 0; ky < kh; ++ky) {
            for (uint kx = 0; kx < kw; ++kx) {
                for (uint ci = 0; ci < cin; ++ci) {
                    const float4 wv = *((device const float4 *)(wts + co + ci * wCi + kx * wKw + ky * wKh));
                    #pragma unroll
                    for (uint i = 0; i < 4u; ++i) {
                        const int x = bx[i] + int(kx * dilx), y = by[i] + int(ky * dily);
                        if (ok[i] && uint(x) < sw && uint(y) < sh) {
                            acc[i] = fma(float4(src[ci + uint(x) * sW + uint(y) * sH + nn[i] * sN]), wv, acc[i]);
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        if (ok[i]) {
            nvc_store4(dst, nvc_epilogue4(acc[i], src, bias, res, kp, ep, co, cin, ox[i], oy[i], nn[i], sw, sh, sW, sH, sN), co, ox[i], oy[i], nn[i], oC, oW, oH, oN, shuf, shC);
        }
    }
}

// Strict FP32 vectorized depthwise 2D convolution (MPS depthwiseConv_3x3 / depthwiseConv3d_cFirst).
// Flattens (ox, c4) across gid.x for 100% active lanes regardless of whether C/4 divides 32,
// with gid.y indexing (oy + n * dh).
static inline __attribute__((always_inline)) void nvconv_dw_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 gid)
{
    const uint sw = cp[0], sh = cp[1], C = cp[3];
    const uint dw = cp[4], dh = cp[5], batch = cp[6];
    const int cOffX = as_type<int>(cp[8]), cOffY = as_type<int>(cp[9]);
    const uint kw = cp[12], kh = cp[13];
    const uint strx = cp[16], stry = cp[17];
    const uint dilx = cp[20], dily = cp[21];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wKw = kp[29], wKh = kp[30];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint ep = epi & 0xffu;

    const uint c4 = C >> 2u;
    const uint xc = gid.x, yz = gid.y;
    if (xc >= c4 * dw || yz >= dh * batch) return;
    const uint ox = xc / c4;
    const uint co = (xc - ox * c4) * 4u;
    const uint n = (batch > 1u) ? (yz / dh) : 0u;
    const uint oy = (batch > 1u) ? (yz - n * dh) : yz;
    const int bx = int(ox * strx) + cOffX - int((kw >> 1u) * dilx);
    const int by = int(oy * stry) + cOffY - int((kh >> 1u) * dily);
    device const float *sBatch = src + n * sN + co;
    float4 acc = float4(0.0f);
    if (kw == 3u && kh == 3u) {
        #pragma unroll
        for (uint ky = 0; ky < 3u; ++ky) {
            const int y = by + int(ky * dily);
            if (uint(y) < sh) {
                device const float *row = sBatch + uint(y) * sH;
                const uint wy = co + ky * wKh;
                #pragma unroll
                for (uint kx = 0; kx < 3u; ++kx) {
                    const int x = bx + int(kx * dilx);
                    if (uint(x) < sw) {
                        acc = fma(*((device const float4 *)(row + uint(x) * sW)),
                                  *((device const float4 *)(wts + wy + kx * wKw)), acc);
                    }
                }
            }
        }
    } else {
        for (uint ky = 0; ky < kh; ++ky) {
            const int y = by + int(ky * dily);
            if (uint(y) < sh) {
                device const float *row = sBatch + uint(y) * sH;
                const uint wy = co + ky * wKh;
                for (uint kx = 0; kx < kw; ++kx) {
                    const int x = bx + int(kx * dilx);
                    if (uint(x) < sw) {
                        acc = fma(*((device const float4 *)(row + uint(x) * sW)),
                                  *((device const float4 *)(wts + wy + kx * wKw)), acc);
                    }
                }
            }
        }
    }
    const float4 v = nvc_epilogue4(acc, src, bias, res, kp, ep, co, C, ox, oy, n, sw, sh, sW, sH, sN);
    *((device float4 *)(dst + co + ox * oW + oy * oH + n * oN)) = v;
}

#if NVCONV_HAS_MMA
// =============================================================================
// FP16-in / FP32-acc (and wide FP16-acc) Tensor Core HMMA.1688/16816 kernels
// =============================================================================

// General (cin % 4 == 0) single-buffered 64x32x32, 256 threads = 4x2 warps of 16x16 (7,680 B smem).
static inline __attribute__((always_inline)) void nvconv_f32v_gen_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *Ah, threadgroup half *Bh)
{
    constexpr uint BM = 64u, BN = 32u, BK = 32u, SA = 40u, SB = 40u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const bool isK1 = (kw == 1u && kh == 1u);
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k = lid >> 3u, b_n4 = (lid & 7u) * 4u;
    uint am_n[2]; int am_bx[2], am_by[2]; bool am_ok[2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint am = m0 + a_m0 + 32u * i;
        am_ok[i] = am < M;
        const uint aox = am % dw, at2 = am / dw, aoy = at2 % dh;
        am_n[i] = at2 / dh; am_bx[i] = int(aox * strx) + offx; am_by[i] = int(aoy * stry) + offy;
    }
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = (sg >> 1u) * 16u, wn = (sg & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint k0 = 0; k0 < K; k0 += BK) {
        const uint kA = k0 + a_k4;
        const bool aok = kA < K;
        uint aci = 0u, aix = 0u, aiy = 0u;
        if (aok) {
            if (isK1) aci = kA;
            else { aci = kA % cin; const uint t = kA / cin; aix = t % kw; aiy = t / kw; }
        }
        #pragma unroll
        for (uint i = 0; i < 2u; ++i) {
            half4 hv = half4(0.0h);
            if (aok && am_ok[i]) {
                const int x = am_bx[i] + int(aix * dilx), y = am_by[i] + int(aiy * dily);
                if (uint(x) < sw && uint(y) < sh)
                    hv = half4(*((device const float4 *)(src + aci + uint(x) * sW + uint(y) * sH + am_n[i] * sN)));
            }
            *((threadgroup half4 *)(Ah + (a_m0 + 32u * i) * SA + a_k4)) = hv;
        }
        const uint kB = k0 + b_k;
        half4 bhv = half4(0.0h);
        if (cokB && kB < K) {
            uint bci = kB, bix = 0u, biy = 0u;
            if (!isK1) { bci = kB % cin; const uint t = kB / cin; bix = t % kw; biy = t / kw; }
            bhv = half4(*((device const float4 *)(wts + coB + bci * wCi + bix * wKw + biy * wKh)));
        }
        *((threadgroup half4 *)(Bh + b_k * SB + b_n4)) = bhv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        NVC_HMMA_LOOP(2u, 2u, Ah, Bh, SA, SB);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(Ah);
    const uint lane = lid & 31u, wBase = sg * 128u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u, co = n0 + wn + stCol;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        simdgroup_store(acc[mi][0], Cs + wBase + 0u, 16u);
        simdgroup_store(acc[mi][1], Cs + wBase + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (m < M && co < N) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            nvc_store4(dst, nvc_epilogue4(*((threadgroup float4 *)(Cs + wBase + stRow * 16u + stCol)), src, bias, res, kp, ep, co, cin, ox, oy, n, sw, sh, sW, sH, sN), co, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// FAST32 (cin % 32 == 0) static ping-pong 64x32x32, 256 threads = 4x2 warps of 16x16 (15,360 B smem).
static inline __attribute__((always_inline)) void nvconv_f32vf_pp_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *As0, threadgroup half *As1, threadgroup half *Bs0, threadgroup half *Bs1)
{
    constexpr uint BM = 64u, BN = 32u, BK = 32u, SA = 40u, SB = 40u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k = lid >> 3u, b_n4 = (lid & 7u) * 4u;
    uint nA0, nA1; int bx0, by0, bx1, by1; bool ok0, ok1;
    {
        uint am = m0 + a_m0; ok0 = am < M; uint ox = am % dw, t = am / dw; nA0 = t / dh; bx0 = int(ox * strx) + offx; by0 = int((t % dh) * stry) + offy;
        am = m0 + a_m0 + 32u; ok1 = am < M; ox = am % dw; t = am / dw; nA1 = t / dh; bx1 = int(ox * strx) + offx; by1 = int((t % dh) * stry) + offy;
    }
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = (sg >> 1u) * 16u, wn = (sg & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    uint ci = 0u, ix = 0u, iy = 0u;
    *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = NVC_LD_A(ok0, bx0, by0, nA0, 0u, 0u, 0u);
    *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = NVC_LD_A(ok1, bx1, by1, nA1, 0u, 0u, 0u);
    *((threadgroup half4 *)(Bs0 + b_k * SB + b_n4)) = cokB ? half4(*((device const float4 *)(wts + coB + b_k * wCi))) : half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= K; k0 += 64u) {
        ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
        half4 aR0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
        half4 aR1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
        half4 bR = cokB ? half4(*((device const float4 *)(wts + coB + ix * wKw + iy * wKh + (ci + b_k) * wCi))) : half4(0.0h);
        NVC_HMMA_LOOP(2u, 2u, As0, Bs0, SA, SB);
        *((threadgroup half4 *)(As1 + a_m0 * SA + a_k4)) = aR0;
        *((threadgroup half4 *)(As1 + (a_m0 + 32u) * SA + a_k4)) = aR1;
        *((threadgroup half4 *)(Bs1 + b_k * SB + b_n4)) = bR;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool more = (k0 + 64u < K);
        if (more) {
            ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
            aR0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
            aR1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
            bR = cokB ? half4(*((device const float4 *)(wts + coB + ix * wKw + iy * wKh + (ci + b_k) * wCi))) : half4(0.0h);
        }
        NVC_HMMA_LOOP(2u, 2u, As1, Bs1, SA, SB);
        if (more) {
            *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = aR0;
            *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = aR1;
            *((threadgroup half4 *)(Bs0 + b_k * SB + b_n4)) = bR;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < K) NVC_HMMA_LOOP(2u, 2u, As0, Bs0, SA, SB);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(As0);
    const uint lane = lid & 31u, wBase = sg * 128u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u, co = n0 + wn + stCol;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        simdgroup_store(acc[mi][0], Cs + wBase + 0u, 16u);
        simdgroup_store(acc[mi][1], Cs + wBase + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (m < M && co < N) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            nvc_store4(dst, nvc_epilogue4(*((threadgroup float4 *)(Cs + wBase + stRow * 16u + stCol)), src, bias, res, kp, ep, co, cin, ox, oy, n, sw, sh, sW, sH, sN), co, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// FAST32 (cin % 32 == 0) static ping-pong 64x32x32, 128 threads = 4x1 warps of 16x32 (15,360 B smem).
static inline __attribute__((always_inline)) void nvconv_f64x32f_pp_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *As0, threadgroup half *As1, threadgroup half *Bs0, threadgroup half *Bs1)
{
    constexpr uint BM = 64u, BN = 32u, BK = 32u, SA = 40u, SB = 40u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k0 = lid >> 3u, b_n4 = (lid & 7u) * 4u;
    uint nA0, nA1, nA2, nA3; int bx0, by0, bx1, by1, bx2, by2, bx3, by3; bool ok0, ok1, ok2, ok3;
    #define NVC_INIT_AM(OFF, OK, BX, BY, NN) do { uint am = m0 + a_m0 + (OFF); OK = am < M; uint ox = am % dw, t = am / dw; NN = t / dh; BX = int(ox * strx) + offx; BY = int((t % dh) * stry) + offy; } while (0)
    NVC_INIT_AM(0u, ok0, bx0, by0, nA0); NVC_INIT_AM(16u, ok1, bx1, by1, nA1);
    NVC_INIT_AM(32u, ok2, bx2, by2, nA2); NVC_INIT_AM(48u, ok3, bx3, by3, nA3);
    #undef NVC_INIT_AM
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = sg * 16u, wn = 0u;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    uint ci = 0u, ix = 0u, iy = 0u;
    *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = NVC_LD_A(ok0, bx0, by0, nA0, 0u, 0u, 0u);
    *((threadgroup half4 *)(As0 + (a_m0 + 16u) * SA + a_k4)) = NVC_LD_A(ok1, bx1, by1, nA1, 0u, 0u, 0u);
    *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = NVC_LD_A(ok2, bx2, by2, nA2, 0u, 0u, 0u);
    *((threadgroup half4 *)(As0 + (a_m0 + 48u) * SA + a_k4)) = NVC_LD_A(ok3, bx3, by3, nA3, 0u, 0u, 0u);
    *((threadgroup half4 *)(Bs0 + b_k0 * SB + b_n4)) = cokB ? half4(*((device const float4 *)(wts + coB + b_k0 * wCi))) : half4(0.0h);
    *((threadgroup half4 *)(Bs0 + (b_k0 + 16u) * SB + b_n4)) = cokB ? half4(*((device const float4 *)(wts + coB + (b_k0 + 16u) * wCi))) : half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= K; k0 += 64u) {
        ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
        half4 a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy), a1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
        half4 a2 = NVC_LD_A(ok2, bx2, by2, nA2, ci, ix, iy), a3 = NVC_LD_A(ok3, bx3, by3, nA3, ci, ix, iy);
        uint wb = coB + ix * wKw + iy * wKh + (ci + b_k0) * wCi;
        half4 b0 = cokB ? half4(*((device const float4 *)(wts + wb))) : half4(0.0h);
        half4 b1 = cokB ? half4(*((device const float4 *)(wts + wb + 16u * wCi))) : half4(0.0h);
        NVC_HMMA_LOOP(2u, 4u, As0, Bs0, SA, SB);
        *((threadgroup half4 *)(As1 + a_m0 * SA + a_k4)) = a0;
        *((threadgroup half4 *)(As1 + (a_m0 + 16u) * SA + a_k4)) = a1;
        *((threadgroup half4 *)(As1 + (a_m0 + 32u) * SA + a_k4)) = a2;
        *((threadgroup half4 *)(As1 + (a_m0 + 48u) * SA + a_k4)) = a3;
        *((threadgroup half4 *)(Bs1 + b_k0 * SB + b_n4)) = b0;
        *((threadgroup half4 *)(Bs1 + (b_k0 + 16u) * SB + b_n4)) = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool more = (k0 + 64u < K);
        if (more) {
            ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
            a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy); a1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
            a2 = NVC_LD_A(ok2, bx2, by2, nA2, ci, ix, iy); a3 = NVC_LD_A(ok3, bx3, by3, nA3, ci, ix, iy);
            wb = coB + ix * wKw + iy * wKh + (ci + b_k0) * wCi;
            b0 = cokB ? half4(*((device const float4 *)(wts + wb))) : half4(0.0h);
            b1 = cokB ? half4(*((device const float4 *)(wts + wb + 16u * wCi))) : half4(0.0h);
        }
        NVC_HMMA_LOOP(2u, 4u, As1, Bs1, SA, SB);
        if (more) {
            *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = a0;
            *((threadgroup half4 *)(As0 + (a_m0 + 16u) * SA + a_k4)) = a1;
            *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = a2;
            *((threadgroup half4 *)(As0 + (a_m0 + 48u) * SA + a_k4)) = a3;
            *((threadgroup half4 *)(Bs0 + b_k0 * SB + b_n4)) = b0;
            *((threadgroup half4 *)(Bs0 + (b_k0 + 16u) * SB + b_n4)) = b1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < K) NVC_HMMA_LOOP(2u, 4u, As0, Bs0, SA, SB);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(As0);
    const uint lane = lid & 31u, wBase = sg * 256u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u;
    const uint co0 = n0 + stCol, co1 = co0 + 16u;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) simdgroup_store(acc[mi][j], Cs + wBase + j * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (m < M) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            if (co0 < N) nvc_store4(dst, nvc_epilogue4(*((threadgroup float4 *)(Cs + wBase + stRow * 32u + stCol)), src, bias, res, kp, ep, co0, cin, ox, oy, n, sw, sh, sW, sH, sN), co0, ox, oy, n, oC, oW, oH, oN, shuf, shC);
            if (co1 < N) nvc_store4(dst, nvc_epilogue4(*((threadgroup float4 *)(Cs + wBase + stRow * 32u + stCol + 16u)), src, bias, res, kp, ep, co1, cin, ox, oy, n, sw, sh, sW, sH, sN), co1, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// General (cin % 4 == 0) single-buffered 64x64x32, 256 threads = 4x2 warps of 16x32 (9,728 B smem).
static inline __attribute__((always_inline)) void nvconv_f64v_gen_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *Ah, threadgroup half *Bh)
{
    constexpr uint BM = 64u, BN = 64u, BK = 32u, SA = 40u, SB = 72u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const bool isK1 = (kw == 1u && kh == 1u);
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k0 = lid >> 4u, b_n4 = (lid & 15u) * 4u;
    uint am_n[2]; int am_bx[2], am_by[2]; bool am_ok[2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint am = m0 + a_m0 + 32u * i;
        am_ok[i] = am < M;
        const uint aox = am % dw, at2 = am / dw, aoy = at2 % dh;
        am_n[i] = at2 / dh; am_bx[i] = int(aox * strx) + offx; am_by[i] = int(aoy * stry) + offy;
    }
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = (sg >> 1u) * 16u, wn = (sg & 1u) * 32u;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint k0 = 0; k0 < K; k0 += BK) {
        const uint kA = k0 + a_k4;
        const bool aok = kA < K;
        uint aci = 0u, aix = 0u, aiy = 0u;
        if (aok) {
            if (isK1) aci = kA;
            else { aci = kA % cin; const uint t = kA / cin; aix = t % kw; aiy = t / kw; }
        }
        #pragma unroll
        for (uint i = 0; i < 2u; ++i) {
            half4 hv = half4(0.0h);
            if (aok && am_ok[i]) {
                const int x = am_bx[i] + int(aix * dilx), y = am_by[i] + int(aiy * dily);
                if (uint(x) < sw && uint(y) < sh)
                    hv = half4(*((device const float4 *)(src + aci + uint(x) * sW + uint(y) * sH + am_n[i] * sN)));
            }
            *((threadgroup half4 *)(Ah + (a_m0 + 32u * i) * SA + a_k4)) = hv;
        }
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            const uint kk = b_k0 + 16u * j, kB = k0 + kk;
            half4 bhv = half4(0.0h);
            if (cokB && kB < K) {
                uint bci = kB, bix = 0u, biy = 0u;
                if (!isK1) { bci = kB % cin; const uint t = kB / cin; bix = t % kw; biy = t / kw; }
                bhv = half4(*((device const float4 *)(wts + coB + bci * wCi + bix * wKw + biy * wKh)));
            }
            *((threadgroup half4 *)(Bh + kk * SB + b_n4)) = bhv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        NVC_HMMA_LOOP(2u, 4u, Ah, Bh, SA, SB);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(Ah);
    const uint lane = lid & 31u, wBase = sg * 128u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        const uint m = m0 + wm + mi * 8u + stRow;
        const bool mok = m < M;
        const uint ox = mok ? (m % dw) : 0u, t2 = mok ? (m / dw) : 0u, oy = t2 % dh, n = t2 / dh;
        #pragma unroll
        for (uint nb = 0; nb < 2u; ++nb) {
            simdgroup_store(acc[mi][nb * 2u + 0u], Cs + wBase + 0u, 16u);
            simdgroup_store(acc[mi][nb * 2u + 1u], Cs + wBase + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint co = n0 + wn + nb * 16u + stCol;
            if (mok && co < N)
                nvc_store4(dst, nvc_epilogue4(*((threadgroup float4 *)(Cs + wBase + stRow * 16u + stCol)), src, bias, res, kp, ep, co, cin, ox, oy, n, sw, sh, sW, sH, sN), co, ox, oy, n, oC, oW, oH, oN, shuf, shC);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// FAST32 (cin % 32 == 0) static ping-pong 64x64x32, 256 threads = 4x2 warps of 16x32 (19,456 B smem).
static inline __attribute__((always_inline)) void nvconv_f64vf_pp_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *As0, threadgroup half *As1, threadgroup half *Bs0, threadgroup half *Bs1)
{
    constexpr uint BM = 64u, BN = 64u, BK = 32u, SA = 40u, SB = 72u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k0 = lid >> 4u, b_n4 = (lid & 15u) * 4u;
    uint nA0, nA1; int bx0, by0, bx1, by1; bool ok0, ok1;
    {
        uint am = m0 + a_m0; ok0 = am < M; uint ox = am % dw, t = am / dw; nA0 = t / dh; bx0 = int(ox * strx) + offx; by0 = int((t % dh) * stry) + offy;
        am = m0 + a_m0 + 32u; ok1 = am < M; ox = am % dw; t = am / dw; nA1 = t / dh; bx1 = int(ox * strx) + offx; by1 = int((t % dh) * stry) + offy;
    }
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = (sg >> 1u) * 16u, wn = (sg & 1u) * 32u;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    uint ci = 0u, ix = 0u, iy = 0u;
    *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = NVC_LD_A(ok0, bx0, by0, nA0, 0u, 0u, 0u);
    *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = NVC_LD_A(ok1, bx1, by1, nA1, 0u, 0u, 0u);
    *((threadgroup half4 *)(Bs0 + b_k0 * SB + b_n4)) = cokB ? half4(*((device const float4 *)(wts + coB + b_k0 * wCi))) : half4(0.0h);
    *((threadgroup half4 *)(Bs0 + (b_k0 + 16u) * SB + b_n4)) = cokB ? half4(*((device const float4 *)(wts + coB + (b_k0 + 16u) * wCi))) : half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= K; k0 += 64u) {
        ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
        half4 aR0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
        half4 aR1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
        uint wb = coB + ix * wKw + iy * wKh + (ci + b_k0) * wCi;
        half4 bR0 = cokB ? half4(*((device const float4 *)(wts + wb))) : half4(0.0h);
        half4 bR1 = cokB ? half4(*((device const float4 *)(wts + wb + 16u * wCi))) : half4(0.0h);
        NVC_HMMA_LOOP(2u, 4u, As0, Bs0, SA, SB);
        *((threadgroup half4 *)(As1 + a_m0 * SA + a_k4)) = aR0;
        *((threadgroup half4 *)(As1 + (a_m0 + 32u) * SA + a_k4)) = aR1;
        *((threadgroup half4 *)(Bs1 + b_k0 * SB + b_n4)) = bR0;
        *((threadgroup half4 *)(Bs1 + (b_k0 + 16u) * SB + b_n4)) = bR1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool more = (k0 + 64u < K);
        if (more) {
            ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
            aR0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
            aR1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
            wb = coB + ix * wKw + iy * wKh + (ci + b_k0) * wCi;
            bR0 = cokB ? half4(*((device const float4 *)(wts + wb))) : half4(0.0h);
            bR1 = cokB ? half4(*((device const float4 *)(wts + wb + 16u * wCi))) : half4(0.0h);
        }
        NVC_HMMA_LOOP(2u, 4u, As1, Bs1, SA, SB);
        if (more) {
            *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = aR0;
            *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = aR1;
            *((threadgroup half4 *)(Bs0 + b_k0 * SB + b_n4)) = bR0;
            *((threadgroup half4 *)(Bs0 + (b_k0 + 16u) * SB + b_n4)) = bR1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < K) NVC_HMMA_LOOP(2u, 4u, As0, Bs0, SA, SB);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(As0);
    const uint lane = lid & 31u, wBase = sg * 128u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        const uint m = m0 + wm + mi * 8u + stRow;
        const bool mok = m < M;
        const uint ox = mok ? (m % dw) : 0u, t2 = mok ? (m / dw) : 0u, oy = t2 % dh, n = t2 / dh;
        #pragma unroll
        for (uint nb = 0; nb < 2u; ++nb) {
            simdgroup_store(acc[mi][nb * 2u + 0u], Cs + wBase + 0u, 16u);
            simdgroup_store(acc[mi][nb * 2u + 1u], Cs + wBase + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint co = n0 + wn + nb * 16u + stCol;
            if (mok && co < N)
                nvc_store4(dst, nvc_epilogue4(*((threadgroup float4 *)(Cs + wBase + stRow * 16u + stCol)), src, bias, res, kp, ep, co, cin, ox, oy, n, sw, sh, sW, sH, sN), co, ox, oy, n, oC, oW, oH, oN, shuf, shC);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// FAST32 (cin % 32 == 0) static ping-pong 64x128x32 FP16-accumulate, 256 threads = 2x4 warps of 32x32 (27,648 B smem).
// Only selected when element-wise verification against MPS FP32 passes at NVMTL_NVCONV_FP16=3 with NVMTL_NVCONV_F16ACC=1 (strict FP32 epilogue).
static inline __attribute__((always_inline)) void nvconv_f64x128h_pp_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *As0, threadgroup half *As1, threadgroup half *Bs0, threadgroup half *Bs1)
{
    constexpr uint BM = 64u, BN = 128u, BK = 32u, SA = 40u, SB = 136u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k0 = lid >> 5u, b_n4 = (lid & 31u) * 4u;
    uint nA0, nA1; int bx0, by0, bx1, by1; bool ok0, ok1;
    {
        uint am = m0 + a_m0; ok0 = am < M; uint ox = am % dw, t = am / dw; nA0 = t / dh; bx0 = int(ox * strx) + offx; by0 = int((t % dh) * stry) + offy;
        am = m0 + a_m0 + 32u; ok1 = am < M; ox = am % dw; t = am / dw; nA1 = t / dh; bx1 = int(ox * strx) + offx; by1 = int((t % dh) * stry) + offy;
    }
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = (sg >> 2u) * 32u, wn = (sg & 3u) * 32u;
    simdgroup_half8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = simdgroup_half8x8(0.0h);

    uint ci = 0u, ix = 0u, iy = 0u;
    *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = NVC_LD_A(ok0, bx0, by0, nA0, 0u, 0u, 0u);
    *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = NVC_LD_A(ok1, bx1, by1, nA1, 0u, 0u, 0u);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j)
        *((threadgroup half4 *)(Bs0 + (b_k0 + 8u * j) * SB + b_n4)) =
            cokB ? half4(*((device const float4 *)(wts + coB + (b_k0 + 8u * j) * wCi))) : half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= K; k0 += 64u) {
        ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
        half4 a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
        half4 a1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
        uint wb = coB + ix * wKw + iy * wKh + (ci + b_k0) * wCi;
        half4 b0 = cokB ? half4(*((device const float4 *)(wts + wb))) : half4(0.0h);
        half4 b1 = cokB ? half4(*((device const float4 *)(wts + wb + 8u * wCi))) : half4(0.0h);
        half4 b2 = cokB ? half4(*((device const float4 *)(wts + wb + 16u * wCi))) : half4(0.0h);
        half4 b3 = cokB ? half4(*((device const float4 *)(wts + wb + 24u * wCi))) : half4(0.0h);
        NVC_HMMA_LOOP(4u, 4u, As0, Bs0, SA, SB);
        *((threadgroup half4 *)(As1 + a_m0 * SA + a_k4)) = a0;
        *((threadgroup half4 *)(As1 + (a_m0 + 32u) * SA + a_k4)) = a1;
        *((threadgroup half4 *)(Bs1 + b_k0 * SB + b_n4)) = b0;
        *((threadgroup half4 *)(Bs1 + (b_k0 + 8u) * SB + b_n4)) = b1;
        *((threadgroup half4 *)(Bs1 + (b_k0 + 16u) * SB + b_n4)) = b2;
        *((threadgroup half4 *)(Bs1 + (b_k0 + 24u) * SB + b_n4)) = b3;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool more = (k0 + 64u < K);
        if (more) {
            ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
            a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
            a1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
            wb = coB + ix * wKw + iy * wKh + (ci + b_k0) * wCi;
            b0 = cokB ? half4(*((device const float4 *)(wts + wb))) : half4(0.0h);
            b1 = cokB ? half4(*((device const float4 *)(wts + wb + 8u * wCi))) : half4(0.0h);
            b2 = cokB ? half4(*((device const float4 *)(wts + wb + 16u * wCi))) : half4(0.0h);
            b3 = cokB ? half4(*((device const float4 *)(wts + wb + 24u * wCi))) : half4(0.0h);
        }
        NVC_HMMA_LOOP(4u, 4u, As1, Bs1, SA, SB);
        if (more) {
            *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = a0;
            *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = a1;
            *((threadgroup half4 *)(Bs0 + b_k0 * SB + b_n4)) = b0;
            *((threadgroup half4 *)(Bs0 + (b_k0 + 8u) * SB + b_n4)) = b1;
            *((threadgroup half4 *)(Bs0 + (b_k0 + 16u) * SB + b_n4)) = b2;
            *((threadgroup half4 *)(Bs0 + (b_k0 + 24u) * SB + b_n4)) = b3;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < K) NVC_HMMA_LOOP(4u, 4u, As0, Bs0, SA, SB);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half *Ch = As0; // 8 * 256 * 2 = 4,096 B <= 5,120 B
    const uint lane = lid & 31u, wBase = sg * 256u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u;
    const uint co0 = n0 + wn + stCol, co1 = co0 + 16u;
    #pragma unroll
    for (uint mi = 0; mi < 4u; ++mi) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) simdgroup_store(acc[mi][j], Ch + wBase + j * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (m < M) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            if (co0 < N) nvc_store4(dst, nvc_epilogue4(float4(*((threadgroup half4 *)(Ch + wBase + stRow * 32u + stCol))), src, bias, res, kp, ep, co0, cin, ox, oy, n, sw, sh, sW, sH, sN), co0, ox, oy, n, oC, oW, oH, oN, shuf, shC);
            if (co1 < N) nvc_store4(dst, nvc_epilogue4(float4(*((threadgroup half4 *)(Ch + wBase + stRow * 32u + stCol + 16u))), src, bias, res, kp, ep, co1, cin, ox, oy, n, sw, sh, sW, sH, sN), co1, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// FAST32 (cin % 32 == 0) static ping-pong 64x64x32 FP16-accumulate, 256 threads = 4x2 warps of 16x32 (19,456 B smem).
// Only selected when element-wise verification against MPS FP32 passes at NVMTL_NVCONV_FP16=3 with NVMTL_NVCONV_F16ACC=1 (strict FP32 epilogue).
static inline __attribute__((always_inline)) void nvconv_f64x64h_pp_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *As0, threadgroup half *As1, threadgroup half *Bs0, threadgroup half *Bs1)
{
    constexpr uint BM = 64u, BN = 64u, BK = 32u, SA = 40u, SB = 72u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k0 = lid >> 4u, b_n4 = (lid & 15u) * 4u;
    uint nA0, nA1; int bx0, by0, bx1, by1; bool ok0, ok1;
    {
        uint am = m0 + a_m0; ok0 = am < M; uint ox = am % dw, t = am / dw; nA0 = t / dh; bx0 = int(ox * strx) + offx; by0 = int((t % dh) * stry) + offy;
        am = m0 + a_m0 + 32u; ok1 = am < M; ox = am % dw; t = am / dw; nA1 = t / dh; bx1 = int(ox * strx) + offx; by1 = int((t % dh) * stry) + offy;
    }
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = (sg >> 1u) * 16u, wn = (sg & 1u) * 32u;
    simdgroup_half8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = simdgroup_half8x8(0.0h);

    uint ci = 0u, ix = 0u, iy = 0u;
    *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = NVC_LD_A(ok0, bx0, by0, nA0, 0u, 0u, 0u);
    *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = NVC_LD_A(ok1, bx1, by1, nA1, 0u, 0u, 0u);
    *((threadgroup half4 *)(Bs0 + b_k0 * SB + b_n4)) =
        cokB ? half4(*((device const float4 *)(wts + coB + b_k0 * wCi))) : half4(0.0h);
    *((threadgroup half4 *)(Bs0 + (b_k0 + 16u) * SB + b_n4)) =
        cokB ? half4(*((device const float4 *)(wts + coB + (b_k0 + 16u) * wCi))) : half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= K; k0 += 64u) {
        ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
        half4 a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
        half4 a1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
        uint wb = coB + ix * wKw + iy * wKh + (ci + b_k0) * wCi;
        half4 b0 = cokB ? half4(*((device const float4 *)(wts + wb))) : half4(0.0h);
        half4 b1 = cokB ? half4(*((device const float4 *)(wts + wb + 16u * wCi))) : half4(0.0h);
        NVC_HMMA_LOOP(2u, 4u, As0, Bs0, SA, SB);
        *((threadgroup half4 *)(As1 + a_m0 * SA + a_k4)) = a0;
        *((threadgroup half4 *)(As1 + (a_m0 + 32u) * SA + a_k4)) = a1;
        *((threadgroup half4 *)(Bs1 + b_k0 * SB + b_n4)) = b0;
        *((threadgroup half4 *)(Bs1 + (b_k0 + 16u) * SB + b_n4)) = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool more = (k0 + 64u < K);
        if (more) {
            ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
            a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
            a1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
            wb = coB + ix * wKw + iy * wKh + (ci + b_k0) * wCi;
            b0 = cokB ? half4(*((device const float4 *)(wts + wb))) : half4(0.0h);
            b1 = cokB ? half4(*((device const float4 *)(wts + wb + 16u * wCi))) : half4(0.0h);
        }
        NVC_HMMA_LOOP(2u, 4u, As1, Bs1, SA, SB);
        if (more) {
            *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = a0;
            *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = a1;
            *((threadgroup half4 *)(Bs0 + b_k0 * SB + b_n4)) = b0;
            *((threadgroup half4 *)(Bs0 + (b_k0 + 16u) * SB + b_n4)) = b1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < K) NVC_HMMA_LOOP(2u, 4u, As0, Bs0, SA, SB);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half *Ch = As0; // 8 * 256 * 2 = 4,096 B <= 5,120 B
    const uint lane = lid & 31u, wBase = sg * 256u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u;
    const uint co0 = n0 + wn + stCol, co1 = co0 + 16u;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) simdgroup_store(acc[mi][j], Ch + wBase + j * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (m < M) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            if (co0 < N) nvc_store4(dst, nvc_epilogue4(float4(*((threadgroup half4 *)(Ch + wBase + stRow * 32u + stCol))), src, bias, res, kp, ep, co0, cin, ox, oy, n, sw, sh, sW, sH, sN), co0, ox, oy, n, oC, oW, oH, oN, shuf, shC);
            if (co1 < N) nvc_store4(dst, nvc_epilogue4(float4(*((threadgroup half4 *)(Ch + wBase + stRow * 32u + stCol + 16u))), src, bias, res, kp, ep, co1, cin, ox, oy, n, sw, sh, sW, sH, sN), co1, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// FAST32 (cin % 32 == 0) single-buffered 128x128x32 FP16-accumulate, 512 threads = 4x4 warps of 32x32 (18,944 B smem).
// Fits inside 32 KB threadgroup memory while leaving ample L1 for input/weight reuse and hoisting channel-shuffle offsets.
// Gated on NVMTL_NVCONV_FP16=3 + NVMTL_NVCONV_F16ACC=1.
static inline __attribute__((always_inline)) void nvconv_f128x128h_sb_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *As, threadgroup half *Bs)
{
    constexpr uint BM = 128u, BN = 128u, BK = 32u, SA = 40u, SB = 136u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k0 = lid >> 5u, b_n4 = (lid & 31u) * 4u;
    uint nA0, nA1; int bx0, by0, bx1, by1; bool ok0, ok1;
    {
        uint am = m0 + a_m0; ok0 = am < M; uint ox = am % dw, t = am / dw; nA0 = t / dh; bx0 = int(ox * strx) + offx; by0 = int((t % dh) * stry) + offy;
        am = m0 + a_m0 + 64u; ok1 = am < M; ox = am % dw; t = am / dw; nA1 = t / dh; bx1 = int(ox * strx) + offx; by1 = int((t % dh) * stry) + offy;
    }
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = (sg >> 2u) * 32u, wn = (sg & 3u) * 32u;
    simdgroup_half8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = simdgroup_half8x8(0.0h);

    uint ci = 0u, ix = 0u, iy = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        *((threadgroup half4 *)(As + a_m0 * SA + a_k4)) = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
        *((threadgroup half4 *)(As + (a_m0 + 64u) * SA + a_k4)) = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
        const uint wb = coB + ix * wKw + iy * wKh + (ci + b_k0) * wCi;
        *((threadgroup half4 *)(Bs + b_k0 * SB + b_n4)) =
            cokB ? half4(*((device const float4 *)(wts + wb))) : half4(0.0h);
        *((threadgroup half4 *)(Bs + (b_k0 + 16u) * SB + b_n4)) =
            cokB ? half4(*((device const float4 *)(wts + wb + 16u * wCi))) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        NVC_HMMA_LOOP(4u, 4u, As, Bs, SA, SB);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
    }
    threadgroup half *Ch = As; // 16 * 256 * 2 = 8,192 B <= 10,240 B
    const uint lane = lid & 31u, wBase = sg * 256u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u;
    const uint co0 = n0 + wn + stCol, co1 = co0 + 16u;
    const bool cok0 = co0 < N, cok1 = co1 < N;
    const bool fastVec = (shuf == 1u) || (((shC & 3u) == 0u) && (((oW | oH | oN) & 3u) == 0u));
    const uint sOW = oW * shuf, sOH = oH * shuf;
    uint off0 = co0, off1 = co1;
    if (shuf > 1u && fastVec) {
        if (cok0) { const uint q0 = co0 / shC; off0 = (co0 - q0 * shC) + (q0 % shuf) * oW + (q0 / shuf) * oH; }
        if (cok1) { const uint q1 = co1 / shC; off1 = (co1 - q1 * shC) + (q1 % shuf) * oW + (q1 / shuf) * oH; }
    }
    #pragma unroll
    for (uint mi = 0; mi < 4u; ++mi) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) simdgroup_store(acc[mi][j], Ch + wBase + j * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (m < M) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            const uint rb = ox * sOW + oy * sOH + n * oN;
            if (cok0) {
                const float4 v0 = nvc_epilogue4(float4(*((threadgroup half4 *)(Ch + wBase + stRow * 32u + stCol))), src, bias, res, kp, ep, co0, cin, ox, oy, n, sw, sh, sW, sH, sN);
                if (fastVec) *((device float4 *)(dst + rb + off0)) = v0;
                else nvc_store4(dst, v0, co0, ox, oy, n, oC, oW, oH, oN, shuf, shC);
            }
            if (cok1) {
                const float4 v1 = nvc_epilogue4(float4(*((threadgroup half4 *)(Ch + wBase + stRow * 32u + stCol + 16u))), src, bias, res, kp, ep, co1, cin, ox, oy, n, sw, sh, sW, sH, sN);
                if (fastVec) *((device float4 *)(dst + rb + off1)) = v1;
                else nvc_store4(dst, v1, co1, ox, oy, n, oC, oW, oH, oN, shuf, shC);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// FAST32 (cin % 32 == 0) static ping-pong 64x32x32 FP16-accumulate, 256 threads = 4x2 warps of 16x16 (15,360 B smem).
static inline __attribute__((always_inline)) void nvconv_f64x32h_pp_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *As0, threadgroup half *As1, threadgroup half *Bs0, threadgroup half *Bs1)
{
    constexpr uint BM = 64u, BN = 32u, BK = 32u, SA = 40u, SB = 40u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k = lid >> 3u, b_n4 = (lid & 7u) * 4u;
    uint nA0, nA1; int bx0, by0, bx1, by1; bool ok0, ok1;
    {
        uint am = m0 + a_m0; ok0 = am < M; uint ox = am % dw, t = am / dw; nA0 = t / dh; bx0 = int(ox * strx) + offx; by0 = int((t % dh) * stry) + offy;
        am = m0 + a_m0 + 32u; ok1 = am < M; ox = am % dw; t = am / dw; nA1 = t / dh; bx1 = int(ox * strx) + offx; by1 = int((t % dh) * stry) + offy;
    }
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = (sg >> 1u) * 16u, wn = (sg & 1u) * 16u;
    simdgroup_half8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j) acc[i][j] = simdgroup_half8x8(0.0h);

    uint ci = 0u, ix = 0u, iy = 0u;
    *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = NVC_LD_A(ok0, bx0, by0, nA0, 0u, 0u, 0u);
    *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = NVC_LD_A(ok1, bx1, by1, nA1, 0u, 0u, 0u);
    *((threadgroup half4 *)(Bs0 + b_k * SB + b_n4)) =
        cokB ? half4(*((device const float4 *)(wts + coB + b_k * wCi))) : half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= K; k0 += 64u) {
        ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
        half4 a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
        half4 a1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
        half4 b0 = cokB ? half4(*((device const float4 *)(wts + coB + ix * wKw + iy * wKh + (ci + b_k) * wCi))) : half4(0.0h);
        NVC_HMMA_LOOP(2u, 2u, As0, Bs0, SA, SB);
        *((threadgroup half4 *)(As1 + a_m0 * SA + a_k4)) = a0;
        *((threadgroup half4 *)(As1 + (a_m0 + 32u) * SA + a_k4)) = a1;
        *((threadgroup half4 *)(Bs1 + b_k * SB + b_n4)) = b0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool more = (k0 + 64u < K);
        if (more) {
            ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
            a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
            a1 = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
            b0 = cokB ? half4(*((device const float4 *)(wts + coB + ix * wKw + iy * wKh + (ci + b_k) * wCi))) : half4(0.0h);
        }
        NVC_HMMA_LOOP(2u, 2u, As1, Bs1, SA, SB);
        if (more) {
            *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = a0;
            *((threadgroup half4 *)(As0 + (a_m0 + 32u) * SA + a_k4)) = a1;
            *((threadgroup half4 *)(Bs0 + b_k * SB + b_n4)) = b0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < K) NVC_HMMA_LOOP(2u, 2u, As0, Bs0, SA, SB);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half *Ch = As0; // 8 * 128 * 2 = 2,048 B <= 5,120 B
    const uint lane = lid & 31u, wBase = sg * 128u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u, co = n0 + wn + stCol;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        simdgroup_store(acc[mi][0], Ch + wBase + 0u, 16u);
        simdgroup_store(acc[mi][1], Ch + wBase + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (m < M && co < N) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            nvc_store4(dst, nvc_epilogue4(float4(*((threadgroup half4 *)(Ch + wBase + stRow * 16u + stCol))), src, bias, res, kp, ep, co, cin, ox, oy, n, sw, sh, sW, sH, sN), co, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// FAST32 (cin % 32 == 0) static ping-pong 64x64x32 FP16-accumulate, 512 threads = 4x4 warps of 16x16 (19,456 B smem).
// Doubles warp-level parallelism and halves per-thread global loads vs 256-thread f64x64h on small/medium spatial grids.
static inline __attribute__((always_inline)) void nvconv_f64x64h512_pp_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *As0, threadgroup half *As1, threadgroup half *Bs0, threadgroup half *Bs1)
{
    constexpr uint BM = 64u, BN = 64u, BK = 32u, SA = 40u, SB = 72u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k = lid >> 4u, b_n4 = (lid & 15u) * 4u;
    const uint am = m0 + a_m0; const bool ok0 = am < M;
    const uint aox = am % dw, at = am / dw, nA0 = at / dh;
    const int bx0 = int(aox * strx) + offx, by0 = int((at % dh) * stry) + offy;
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = (sg >> 2u) * 16u, wn = (sg & 3u) * 16u;
    simdgroup_half8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j) acc[i][j] = simdgroup_half8x8(0.0h);

    uint ci = 0u, ix = 0u, iy = 0u;
    *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = NVC_LD_A(ok0, bx0, by0, nA0, 0u, 0u, 0u);
    *((threadgroup half4 *)(Bs0 + b_k * SB + b_n4)) =
        cokB ? half4(*((device const float4 *)(wts + coB + b_k * wCi))) : half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= K; k0 += 64u) {
        ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
        half4 a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
        half4 b0 = cokB ? half4(*((device const float4 *)(wts + coB + ix * wKw + iy * wKh + (ci + b_k) * wCi))) : half4(0.0h);
        NVC_HMMA_LOOP(2u, 2u, As0, Bs0, SA, SB);
        *((threadgroup half4 *)(As1 + a_m0 * SA + a_k4)) = a0;
        *((threadgroup half4 *)(Bs1 + b_k * SB + b_n4)) = b0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool more = (k0 + 64u < K);
        if (more) {
            ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
            a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
            b0 = cokB ? half4(*((device const float4 *)(wts + coB + ix * wKw + iy * wKh + (ci + b_k) * wCi))) : half4(0.0h);
        }
        NVC_HMMA_LOOP(2u, 2u, As1, Bs1, SA, SB);
        if (more) {
            *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = a0;
            *((threadgroup half4 *)(Bs0 + b_k * SB + b_n4)) = b0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < K) NVC_HMMA_LOOP(2u, 2u, As0, Bs0, SA, SB);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half *Ch = As0; // 16 * 128 * 2 = 4,096 B <= 5,120 B
    const uint lane = lid & 31u, wBase = sg * 128u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u, co = n0 + wn + stCol;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        simdgroup_store(acc[mi][0], Ch + wBase + 0u, 16u);
        simdgroup_store(acc[mi][1], Ch + wBase + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (m < M && co < N) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            nvc_store4(dst, nvc_epilogue4(float4(*((threadgroup half4 *)(Ch + wBase + stRow * 16u + stCol))), src, bias, res, kp, ep, co, cin, ox, oy, n, sw, sh, sW, sH, sN), co, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// FAST32 (cin % 32 == 0) single-buffered 64x32x32 FP16-accumulate, 512 threads = 4x4 warps of 16x8 (7,680 B smem).
// Maximizes warp occupancy on narrow-output, small-spatial convolutions.
static inline __attribute__((always_inline)) void nvconv_f64x32h512_sb_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *As, threadgroup half *Bs)
{
    constexpr uint BM = 64u, BN = 32u, BK = 32u, SA = 40u, SB = 40u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k = lid >> 3u, b_n4 = (lid & 7u) * 4u;
    const uint am = m0 + a_m0; const bool ok0 = am < M;
    const uint aox = am % dw, at = am / dw, nA0 = at / dh;
    const int bx0 = int(aox * strx) + offx, by0 = int((at % dh) * stry) + offy;
    const uint coB = n0 + b_n4; const bool cokB = (lid < 256u) && (coB < N);
    const uint wm = (sg >> 2u) * 16u, wn = (sg & 3u) * 8u;
    simdgroup_half8x8 acc[2][1];
    acc[0][0] = simdgroup_half8x8(0.0h);
    acc[1][0] = simdgroup_half8x8(0.0h);

    uint ci = 0u, ix = 0u, iy = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        *((threadgroup half4 *)(As + a_m0 * SA + a_k4)) = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
        if (lid < 256u) {
            *((threadgroup half4 *)(Bs + b_k * SB + b_n4)) =
                cokB ? half4(*((device const float4 *)(wts + coB + ix * wKw + iy * wKh + (ci + b_k) * wCi))) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        NVC_HMMA_LOOP(2u, 1u, As, Bs, SA, SB);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
    }
    threadgroup half *Ch = As; // 16 * 64 * 2 = 2,048 B <= 5,120 B
    const uint lane = lid & 31u, wBase = sg * 64u, stRow = lane >> 2u, stCol = (lane & 1u) * 4u, co = n0 + wn + stCol;
    const bool act = (lane & 2u) == 0u;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        simdgroup_store(acc[mi][0], Ch + wBase, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (act && m < M && co < N) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            nvc_store4(dst, nvc_epilogue4(float4(*((threadgroup half4 *)(Ch + wBase + stRow * 8u + stCol))), src, bias, res, kp, ep, co, cin, ox, oy, n, sw, sh, sW, sH, sN), co, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// FAST32 (cin % 32 == 0) single-buffered 64x32x32 FP32-accumulate, 256 threads = 4x2 warps of 16x16 (7,680 B smem).
// Halves shared-memory footprint vs f32vf to retain L1 capacity on 3x3 narrow-output convolutions.
static inline __attribute__((always_inline)) void nvconv_f64x32fs_sb_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *As, threadgroup half *Bs)
{
    constexpr uint BM = 64u, BN = 32u, BK = 32u, SA = 40u, SB = 40u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k = lid >> 3u, b_n4 = (lid & 7u) * 4u;
    uint nA0, nA1; int bx0, by0, bx1, by1; bool ok0, ok1;
    {
        uint am = m0 + a_m0; ok0 = am < M; uint ox = am % dw, t = am / dw; nA0 = t / dh; bx0 = int(ox * strx) + offx; by0 = int((t % dh) * stry) + offy;
        am = m0 + a_m0 + 32u; ok1 = am < M; ox = am % dw; t = am / dw; nA1 = t / dh; bx1 = int(ox * strx) + offx; by1 = int((t % dh) * stry) + offy;
    }
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = (sg >> 1u) * 16u, wn = (sg & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    uint ci = 0u, ix = 0u, iy = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        *((threadgroup half4 *)(As + a_m0 * SA + a_k4)) = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
        *((threadgroup half4 *)(As + (a_m0 + 32u) * SA + a_k4)) = NVC_LD_A(ok1, bx1, by1, nA1, ci, ix, iy);
        *((threadgroup half4 *)(Bs + b_k * SB + b_n4)) =
            cokB ? half4(*((device const float4 *)(wts + coB + ix * wKw + iy * wKh + (ci + b_k) * wCi))) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        NVC_HMMA_LOOP(2u, 2u, As, Bs, SA, SB);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
    }
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(As); // 8 * 128 * 4 = 4,096 B <= 5,120 B
    const uint lane = lid & 31u, wBase = sg * 128u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u, co = n0 + wn + stCol;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        simdgroup_store(acc[mi][0], Cs + wBase + 0u, 16u);
        simdgroup_store(acc[mi][1], Cs + wBase + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (m < M && co < N) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            nvc_store4(dst, nvc_epilogue4(*((threadgroup float4 *)(Cs + wBase + stRow * 16u + stCol)), src, bias, res, kp, ep, co, cin, ox, oy, n, sw, sh, sW, sH, sN), co, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// FAST32 (cin % 32 == 0) static ping-pong 32x64x32 FP32-accumulate, 256 threads = 2x4 warps of 16x16 (14,336 B smem).
// Improves SM load balance over 64x64 on compact spatial grids while halving per-CTA activation reads vs 64x32.
static inline __attribute__((always_inline)) void nvconv_f32x64fp_pp_body(
    device const float *src, device const float *wts, device float *dst,
    device const float *bias, device const float *res, uint epi,
    constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
    threadgroup half *As0, threadgroup half *As1, threadgroup half *Bs0, threadgroup half *Bs1)
{
    constexpr uint BM = 32u, BN = 64u, BK = 32u, SA = 40u, SB = 72u;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf), ep = epi & 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const uint a_k4 = (lid & 7u) * 4u, a_m0 = lid >> 3u;
    const uint b_k0 = lid >> 4u, b_n4 = (lid & 15u) * 4u;
    const uint am = m0 + a_m0; const bool ok0 = am < M;
    const uint aox = am % dw, at = am / dw, nA0 = at / dh;
    const int bx0 = int(aox * strx) + offx, by0 = int((at % dh) * stry) + offy;
    const uint coB = n0 + b_n4; const bool cokB = coB < N;
    const uint wm = (sg >> 2u) * 16u, wn = (sg & 3u) * 16u;
    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    uint ci = 0u, ix = 0u, iy = 0u;
    *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = NVC_LD_A(ok0, bx0, by0, nA0, 0u, 0u, 0u);
    *((threadgroup half4 *)(Bs0 + b_k0 * SB + b_n4)) =
        cokB ? half4(*((device const float4 *)(wts + coB + b_k0 * wCi))) : half4(0.0h);
    *((threadgroup half4 *)(Bs0 + (b_k0 + 16u) * SB + b_n4)) =
        cokB ? half4(*((device const float4 *)(wts + coB + (b_k0 + 16u) * wCi))) : half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k0 = 0u;
    for (; k0 + 64u <= K; k0 += 64u) {
        ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
        half4 a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
        uint wb = coB + ix * wKw + iy * wKh + (ci + b_k0) * wCi;
        half4 b0 = cokB ? half4(*((device const float4 *)(wts + wb))) : half4(0.0h);
        half4 b1 = cokB ? half4(*((device const float4 *)(wts + wb + 16u * wCi))) : half4(0.0h);
        NVC_HMMA_LOOP(2u, 2u, As0, Bs0, SA, SB);
        *((threadgroup half4 *)(As1 + a_m0 * SA + a_k4)) = a0;
        *((threadgroup half4 *)(Bs1 + b_k0 * SB + b_n4)) = b0;
        *((threadgroup half4 *)(Bs1 + (b_k0 + 16u) * SB + b_n4)) = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool more = (k0 + 64u < K);
        if (more) {
            ci += BK; if (ci == cin) { ci = 0u; if (++ix == kw) { ix = 0u; ++iy; } }
            a0 = NVC_LD_A(ok0, bx0, by0, nA0, ci, ix, iy);
            wb = coB + ix * wKw + iy * wKh + (ci + b_k0) * wCi;
            b0 = cokB ? half4(*((device const float4 *)(wts + wb))) : half4(0.0h);
            b1 = cokB ? half4(*((device const float4 *)(wts + wb + 16u * wCi))) : half4(0.0h);
        }
        NVC_HMMA_LOOP(2u, 2u, As1, Bs1, SA, SB);
        if (more) {
            *((threadgroup half4 *)(As0 + a_m0 * SA + a_k4)) = a0;
            *((threadgroup half4 *)(Bs0 + b_k0 * SB + b_n4)) = b0;
            *((threadgroup half4 *)(Bs0 + (b_k0 + 16u) * SB + b_n4)) = b1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k0 < K) NVC_HMMA_LOOP(2u, 2u, As0, Bs0, SA, SB);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(Bs0); // 8 * 128 * 4 = 4,096 B <= 4,608 B
    const uint lane = lid & 31u, wBase = sg * 128u, stRow = lane >> 2u, stCol = (lane & 3u) * 4u, co = n0 + wn + stCol;
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi) {
        simdgroup_store(acc[mi][0], Cs + wBase + 0u, 16u);
        simdgroup_store(acc[mi][1], Cs + wBase + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint m = m0 + wm + mi * 8u + stRow;
        if (m < M && co < N) {
            const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
            nvc_store4(dst, nvc_epilogue4(*((threadgroup float4 *)(Cs + wBase + stRow * 16u + stCol)), src, bias, res, kp, ep, co, cin, ox, oy, n, sw, sh, sW, sH, sN), co, ox, oy, n, oC, oW, oH, oN, shuf, shC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#undef NVC_LD_A
#undef NVC_HMMA_LOOP
#endif

// =============================================================================
// Kernel entry points (nar = 3: no bias, 4: bias, 5: bias + residual)
// =============================================================================

#define NVC_DEF_345_FP(NAME, SMEM_DECL, CALL_ARGS) \
kernel void nvconv3_##NAME(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device float *dst [[buffer(2)]], \
                           constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]], \
                           uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) \
{ SMEM_DECL; nvconv_##NAME##_body(src, wts, dst, nullptr, nullptr, epi, kp, cp, tgp, lid CALL_ARGS); } \
kernel void nvconv4_##NAME(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]], \
                           device float *dst [[buffer(3)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]], \
                           uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) \
{ SMEM_DECL; nvconv_##NAME##_body(src, wts, dst, bias, nullptr, epi, kp, cp, tgp, lid CALL_ARGS); } \
kernel void nvconv5_##NAME(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]], \
                           device const float *res [[buffer(3)]], device float *dst [[buffer(4)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], \
                           constant uint &epi [[buffer(30)]], uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) \
{ SMEM_DECL; nvconv_##NAME##_body(src, wts, dst, bias, res, epi, kp, cp, tgp, lid CALL_ARGS); }

#define NVC_DEF_345_MMA(NAME, BODY, SMEM_DECL, CALL_ARGS) \
kernel void nvconvm3_##NAME(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device float *dst [[buffer(2)]], \
                            constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]], \
                            uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) \
{ SMEM_DECL; BODY(src, wts, dst, nullptr, nullptr, epi, kp, cp, tgp, lid, sg CALL_ARGS); } \
kernel void nvconvm4_##NAME(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]], \
                            device float *dst [[buffer(3)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]], \
                            uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) \
{ SMEM_DECL; BODY(src, wts, dst, bias, nullptr, epi, kp, cp, tgp, lid, sg CALL_ARGS); } \
kernel void nvconvm5_##NAME(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]], \
                            device const float *res [[buffer(3)]], device float *dst [[buffer(4)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], \
                            constant uint &epi [[buffer(30)]], uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) \
{ SMEM_DECL; BODY(src, wts, dst, bias, res, epi, kp, cp, tgp, lid, sg CALL_ARGS); }

#define NVC_COMMA ,
NVC_DEF_345_FP(bv128,   threadgroup float As[16][132]; threadgroup float Bs[16][132], NVC_COMMA As NVC_COMMA Bs)
NVC_DEF_345_FP(bv64,    threadgroup float As[16][68];  threadgroup float Bs[16][68],  NVC_COMMA As NVC_COMMA Bs)
NVC_DEF_345_FP(k1_fp32, threadgroup float As[16][68];  threadgroup float Bs[16][36],  NVC_COMMA As NVC_COMMA Bs)
NVC_DEF_345_FP(c4k1,    , )
NVC_DEF_345_FP(c4in,    , )

#if NVCONV_HAS_MMA
NVC_DEF_345_MMA(s64v32,     nvconv_s64v32_body,       alignas(16) threadgroup half Ah[64 * 40]; alignas(16) threadgroup half Al[64 * 40]; alignas(16) threadgroup half Bh[32 * 40]; alignas(16) threadgroup half Bl[32 * 40], NVC_COMMA Ah NVC_COMMA Al NVC_COMMA Bh NVC_COMMA Bl)
NVC_DEF_345_MMA(f32v,       nvconv_f32v_gen_body,     alignas(16) threadgroup half Ah[64 * 40]; alignas(16) threadgroup half Bh[32 * 40], NVC_COMMA Ah NVC_COMMA Bh)
NVC_DEF_345_MMA(f32vf,      nvconv_f32vf_pp_body,     alignas(16) threadgroup half As0[64 * 40]; alignas(16) threadgroup half As1[64 * 40]; alignas(16) threadgroup half Bs0[32 * 40]; alignas(16) threadgroup half Bs1[32 * 40], NVC_COMMA As0 NVC_COMMA As1 NVC_COMMA Bs0 NVC_COMMA Bs1)
NVC_DEF_345_MMA(f64x32f,    nvconv_f64x32f_pp_body,   alignas(16) threadgroup half As0[64 * 40]; alignas(16) threadgroup half As1[64 * 40]; alignas(16) threadgroup half Bs0[32 * 40]; alignas(16) threadgroup half Bs1[32 * 40], NVC_COMMA As0 NVC_COMMA As1 NVC_COMMA Bs0 NVC_COMMA Bs1)
NVC_DEF_345_MMA(f64v,       nvconv_f64v_gen_body,     alignas(16) threadgroup half Ah[64 * 40]; alignas(16) threadgroup half Bh[32 * 72], NVC_COMMA Ah NVC_COMMA Bh)
NVC_DEF_345_MMA(f64vf,      nvconv_f64vf_pp_body,     alignas(16) threadgroup half As0[64 * 40]; alignas(16) threadgroup half As1[64 * 40]; alignas(16) threadgroup half Bs0[32 * 72]; alignas(16) threadgroup half Bs1[32 * 72], NVC_COMMA As0 NVC_COMMA As1 NVC_COMMA Bs0 NVC_COMMA Bs1)
NVC_DEF_345_MMA(f64x128h,   nvconv_f64x128h_pp_body,  alignas(16) threadgroup half As0[64 * 40]; alignas(16) threadgroup half As1[64 * 40]; alignas(16) threadgroup half Bs0[32 * 136]; alignas(16) threadgroup half Bs1[32 * 136], NVC_COMMA As0 NVC_COMMA As1 NVC_COMMA Bs0 NVC_COMMA Bs1)
NVC_DEF_345_MMA(f64x64h,    nvconv_f64x64h_pp_body,   alignas(16) threadgroup half As0[64 * 40]; alignas(16) threadgroup half As1[64 * 40]; alignas(16) threadgroup half Bs0[32 * 72]; alignas(16) threadgroup half Bs1[32 * 72], NVC_COMMA As0 NVC_COMMA As1 NVC_COMMA Bs0 NVC_COMMA Bs1)
NVC_DEF_345_MMA(f128x128h,  nvconv_f128x128h_sb_body, alignas(16) threadgroup half As[128 * 40]; alignas(16) threadgroup half Bs[32 * 136], NVC_COMMA As NVC_COMMA Bs)
NVC_DEF_345_MMA(f64x32h,    nvconv_f64x32h_pp_body,   alignas(16) threadgroup half As0[64 * 40]; alignas(16) threadgroup half As1[64 * 40]; alignas(16) threadgroup half Bs0[32 * 40]; alignas(16) threadgroup half Bs1[32 * 40], NVC_COMMA As0 NVC_COMMA As1 NVC_COMMA Bs0 NVC_COMMA Bs1)
NVC_DEF_345_MMA(f64x64h512, nvconv_f64x64h512_pp_body,alignas(16) threadgroup half As0[64 * 40]; alignas(16) threadgroup half As1[64 * 40]; alignas(16) threadgroup half Bs0[32 * 72]; alignas(16) threadgroup half Bs1[32 * 72], NVC_COMMA As0 NVC_COMMA As1 NVC_COMMA Bs0 NVC_COMMA Bs1)
NVC_DEF_345_MMA(f64x32h512, nvconv_f64x32h512_sb_body,alignas(16) threadgroup half As[64 * 40]; alignas(16) threadgroup half Bs[32 * 40], NVC_COMMA As NVC_COMMA Bs)
NVC_DEF_345_MMA(f64x32fs,   nvconv_f64x32fs_sb_body,  alignas(16) threadgroup half As[64 * 40]; alignas(16) threadgroup half Bs[32 * 40], NVC_COMMA As NVC_COMMA Bs)
NVC_DEF_345_MMA(f32x64fp,   nvconv_f32x64fp_pp_body,  alignas(16) threadgroup half As0[32 * 40]; alignas(16) threadgroup half As1[32 * 40]; alignas(16) threadgroup half Bs0[32 * 72]; alignas(16) threadgroup half Bs1[32 * 72], NVC_COMMA As0 NVC_COMMA As1 NVC_COMMA Bs0 NVC_COMMA Bs1)
#endif
#undef NVC_COMMA
#undef NVC_DEF_345_FP

kernel void nvconv3_dw(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device float *dst [[buffer(2)]],
                       constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                       uint3 gid [[thread_position_in_grid]])
{ nvconv_dw_body(src, wts, dst, nullptr, nullptr, epi, kp, cp, gid); }
kernel void nvconv4_dw(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                       device float *dst [[buffer(3)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                       uint3 gid [[thread_position_in_grid]])
{ nvconv_dw_body(src, wts, dst, bias, nullptr, epi, kp, cp, gid); }
kernel void nvconv5_dw(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                       device const float *res [[buffer(3)]], device float *dst [[buffer(4)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]],
                       constant uint &epi [[buffer(30)]], uint3 gid [[thread_position_in_grid]])
{ nvconv_dw_body(src, wts, dst, bias, res, epi, kp, cp, gid); }
