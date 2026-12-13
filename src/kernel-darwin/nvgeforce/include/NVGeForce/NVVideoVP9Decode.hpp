//
// NVVideoVP9Decode.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//
// Picture setup, probability packing and backward adaptation adapted from mickys/nvenc vp9dec.c and vp9parse.c (MIT),
// see NOTICE-nvenc-MIT.txt.
//

#ifndef nvgeforce_nvvideovp9decode_hpp
#define nvgeforce_nvvideovp9decode_hpp

#include <stddef.h>
#include <string.h>
#include <nvidia/classes/clc5b0.h>
#include <nvidia/classes/clc7b0.h>
#include <nvidia/video/nvdec_drv.h>
#include "NVVideoVP9.hpp"

static_assert(GIP_ASIC_VP9_CTB_SEG_SIZE == 32 && GIP_ASIC_VERT_FILTER_RAM_SIZE == 16 && GIP_ASIC_BSD_CTRL_RAM_SIZE == 4);
static_assert(VP9_DBLK_TOP_BUF_SIZE(4096) == NVDEC_ALIGN((4096 / 64 + 2) * 2048));
static_assert(kNVVP9MaxTileCols * kNVVP9MaxTileRows * 4 <= 0x1000);

static inline uint64_t nvVP9Align(uint64_t n, uint64_t a) { return (n + a - 1) & ~(a - 1); }

struct NVVP9Layout {
    uint32_t alignedW, alignedH, bps, pitch;
    uint64_t lumaBytes, chromaBytes, stride, dpbBytes;
    uint64_t probsOffset, countsOffset, segOffset[2], tilesOffset, mvOffset[2];
    uint64_t filterOffset, fltAbove, fltBsd, filterBytes, intraOffset, intraBytes, segBytes, mvBytes, bytes;

    bool derive(uint32_t w, uint32_t h, uint32_t depth, bool intraTop) {
        if (!w || !h || w > kNVVP9MaxDimension || h > kNVVP9MaxDimension || (depth != 8 && depth != 10))
            return false;
        alignedW = static_cast<uint32_t>(nvVP9Align(w, 64));
        alignedH = static_cast<uint32_t>(nvVP9Align(h, 64));
        bps = depth > 8 ? 2U : 1U;
        pitch = alignedW * bps;
        lumaBytes = nvVP9Align(static_cast<uint64_t>(pitch) * alignedH + 65536, 4096);
        chromaBytes = nvVP9Align(static_cast<uint64_t>(pitch) * (alignedH / 2) + 65536, 4096);
        stride = lumaBytes + chromaBytes;
        dpbBytes = stride * kNVVP9Slots;
        const uint64_t sbs = static_cast<uint64_t>(alignedW / 64) * (alignedH / 64);
        segBytes = nvVP9Align(sbs * GIP_ASIC_VP9_CTB_SEG_SIZE, 4096);
        mvBytes = nvVP9Align(sbs * 1024, 4096);
        probsOffset = dpbBytes;
        countsOffset = probsOffset + nvVP9Align(sizeof(nvdec_vp9EntropyProbs_t), 4096);
        segOffset[0] = countsOffset + nvVP9Align(sizeof(nvdec_vp9EntropyCounts_t), 4096);
        segOffset[1] = segOffset[0] + segBytes;
        tilesOffset = segOffset[1] + segBytes;
        mvOffset[0] = tilesOffset + 4096;
        mvOffset[1] = mvOffset[0] + mvBytes;
        filterOffset = mvOffset[1] + mvBytes;
        const uint64_t top = static_cast<uint64_t>(VP9_DBLK_TOP_BUF_SIZE(static_cast<int>(alignedW)));
        const uint64_t left = static_cast<uint64_t>(VP9_DBLK_LEFT_BUF_SIZE(static_cast<int>(alignedH)));
        fltAbove = nvVP9Align(top + left, 256);
        fltBsd = fltAbove + nvVP9Align(static_cast<uint64_t>(alignedH) * GIP_ASIC_VERT_FILTER_RAM_SIZE * 64, 256);
        filterBytes = nvVP9Align(fltBsd + nvVP9Align(static_cast<uint64_t>(alignedH) * GIP_ASIC_BSD_CTRL_RAM_SIZE * 64, 256), 4096);
        intraOffset = filterOffset + filterBytes;
        intraBytes = intraTop ? nvVP9Align(static_cast<uint64_t>(alignedW) * 8 * bps, 4096) : 0;
        bytes = nvVP9Align(intraOffset + intraBytes, 65536);
        return bytes <= kNVVP9MaxSessionBytes;
    }
};

static inline void nvVP9PackProbs(nvdec_vp9EntropyProbs_t &e, const NVVP9Probs &p, const NVVP9Frame &f) {
    memset(&e, 0, sizeof(e));
    for (unsigned i = 0; i < 10; ++i) {
        for (unsigned j = 0; j < 10; ++j) {
            memcpy(e.kf_bmode_prob[i][j], kf_y_mode_probs[i][j], 8);
            e.kf_bmode_probB[i][j][0] = kf_y_mode_probs[i][j][8];
        }
        memcpy(e.kf_uv_mode_prob[i], kf_uv_mode_probs[i], 8);
        e.kf_uv_mode_probB[i][0] = kf_uv_mode_probs[i][8];
    }
    if (f.segEnabled && f.segUpdateMap) {
        memcpy(e.mb_segment_tree_probs, f.segTreeProbs, 7);
        memcpy(e.segment_pred_probs, f.segPredProbs, 3);
    } else {
        memset(e.mb_segment_tree_probs, 255, 7);
        memset(e.segment_pred_probs, 255, 3);
    }
    nvdec_vp9AdaptiveEntropyProbs_t &a = e.a;
    for (unsigned i = 0; i < 7; ++i)
        memcpy(a.inter_mode_prob[i], p.interMode[i], 3);
    memcpy(a.intra_inter_prob, p.isInter, 4);
    for (unsigned i = 0; i < 10; ++i) {
        memcpy(a.uv_mode_prob[i], p.uvMode[i], 8);
        a.uv_mode_probB[i][0] = p.uvMode[i][8];
    }
    for (unsigned i = 0; i < 2; ++i) {
        a.tx8x8_prob[i][0] = p.tx8[i][0];
        memcpy(a.tx16x16_prob[i], p.tx16[i], 2);
        memcpy(a.tx32x32_prob[i], p.tx32[i], 3);
    }
    for (unsigned i = 0; i < 4; ++i) {
        memcpy(a.sb_ymode_prob[i], p.yMode[i], 8);
        a.sb_ymode_probB[i][0] = p.yMode[i][8];
    }
    for (unsigned i = 0; i < 16; ++i) {
        memcpy(a.partition_prob[0][i], kf_partition_probs[i], 3);
        memcpy(a.partition_prob[1][i], p.partition[i], 3);
    }
    memcpy(a.switchable_interp_prob, p.interpFilter, sizeof(a.switchable_interp_prob));
    memcpy(a.comp_inter_prob, p.compMode, 5);
    memcpy(a.mbskip_probs, p.skip, 3);
    nvdec_nmv_context &m = a.nmvc;
    memcpy(m.joints, p.mvJoint, 3);
    for (unsigned i = 0; i < 2; ++i) {
        m.sign[i] = p.mvSign[i];
        m.class0[i][0] = p.mvClass0Bit[i];
        memcpy(m.fp[i], p.mvFr[i], 3);
        m.class0_hp[i] = p.mvClass0Hp[i];
        m.hp[i] = p.mvHp[i];
        memcpy(m.classes[i], p.mvClass[i], 10);
        memcpy(m.class0_fp[i], p.mvClass0Fr[i], sizeof(m.class0_fp[i]));
        memcpy(m.bits[i], p.mvBits[i], 10);
    }
    memcpy(a.single_ref_prob, p.singleRef, sizeof(a.single_ref_prob));
    memcpy(a.comp_ref_prob, p.compRef, 5);
    unsigned char(*coef[4])[2][6][6][4] = {a.probCoeffs, a.probCoeffs8x8, a.probCoeffs16x16, a.probCoeffs32x32};
    for (unsigned t = 0; t < 4; ++t)
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned j = 0; j < 2; ++j)
                for (unsigned k = 0; k < 6; ++k)
                    for (unsigned l = 0; l < 6; ++l)
                        memcpy(coef[t][i][j][k][l], p.coef[t][i][j][k][l], 3);
}

static inline uint8_t nvVP9MergeProb(unsigned pre, uint64_t ct0, uint64_t ct1, uint64_t sat, uint64_t maxFactor) {
    const uint64_t den = ct0 + ct1;
    uint64_t prob = 128;
    if (den) {
        const uint64_t q = (ct0 * 256 + (den >> 1)) / den;
        prob = q < 1 ? 1 : q > 255 ? 255 : q;
    }
    const uint64_t count = den < sat ? den : sat;
    const uint64_t factor = maxFactor * count / sat;
    return static_cast<uint8_t>((pre * (256 - factor) + prob * factor + 128) >> 8);
}

static inline uint64_t nvVP9MergeProbs(const int8_t *tree,
                                       unsigned i,
                                       uint8_t *probs,
                                       const uint32_t *counts,
                                       uint64_t sat,
                                       uint64_t maxFactor) {
    const int sl = tree[i], sr = tree[i + 1];
    const uint64_t l = sl <= 0 ? counts[-sl] : nvVP9MergeProbs(tree, static_cast<unsigned>(sl), probs, counts, sat, maxFactor);
    const uint64_t r = sr <= 0 ? counts[-sr] : nvVP9MergeProbs(tree, static_cast<unsigned>(sr), probs, counts, sat, maxFactor);
    probs[i >> 1] = nvVP9MergeProb(probs[i >> 1], l, r, sat, maxFactor);
    return l + r;
}

static inline void nvVP9AdaptTree(const int8_t *tree, uint8_t *probs, const uint32_t *counts) {
    nvVP9MergeProbs(tree, 0, probs, counts, 20, 128);
}

static inline uint8_t nvVP9AdaptBin(uint8_t p, const uint32_t c[2]) { return nvVP9MergeProb(p, c[0], c[1], 20, 128); }

static constexpr int8_t kNVVP9IntraModeTree[18] = {-0, 2, -9, 4, -1, 6, 8, 12, -2, 10, -4, -5, -3, 14, -8, 16, -6, -7};
static constexpr int8_t kNVVP9PartitionTree[6] = {-0, 2, -1, 4, -2, -3};
static constexpr int8_t kNVVP9InterpTree[4] = {-kNVVP9EightTap, 2, -kNVVP9Smooth, -kNVVP9Sharp};
static constexpr int8_t kNVVP9Tx32Tree[6] = {-0, 2, -1, 4, -2, -3};
static constexpr int8_t kNVVP9Tx16Tree[4] = {-0, 2, -1, -2};
static constexpr int8_t kNVVP9Tx8Tree[2] = {-0, -1};
static constexpr int8_t kNVVP9InterModeTree[6] = {-2, 2, -0, 4, -1, -3};
static constexpr int8_t kNVVP9MvJointTree[6] = {-0, 2, -1, 4, -2, -3};
static constexpr int8_t kNVVP9MvClassTree[20] = {-0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10};
static constexpr int8_t kNVVP9MvFrTree[6] = {-0, 2, -1, 4, -2, -3};
static constexpr int8_t kNVVP9SmallTokenTree[6] = {0, 0, -0, 4, -1, -2};

static inline void nvVP9AdaptCoef(NVVP9Probs &p, const nvdec_vp9EntropyCounts_t &c, unsigned updateFactor) {
    for (unsigned t = 0; t < 4; ++t) {
        const unsigned(*cc)[2][6][6][4] = t == 0   ? c.countCoeffs
                                          : t == 1 ? c.countCoeffs8x8
                                          : t == 2 ? c.countCoeffs16x16
                                                   : c.countCoeffs32x32;
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned j = 0; j < 2; ++j)
                for (unsigned k = 0; k < 6; ++k)
                    for (unsigned l = 0; l < (k == 0 ? 3U : 6U); ++l) {
                        const uint32_t *n = cc[i][j][k][l];
                        const uint32_t tokens[3] = {n[0], n[1], n[2]};
                        const uint32_t eob = c.countEobs[t][i][j][k][l];
                        const uint32_t more[2] = {n[3], eob > n[3] ? eob - n[3] : 0};
                        uint8_t *pr = p.coef[t][i][j][k][l];
                        nvVP9MergeProbs(kNVVP9SmallTokenTree, 2, pr, tokens, 24, updateFactor);
                        pr[0] = nvVP9MergeProb(pr[0], more[0], more[1], 24, updateFactor);
                    }
    }
}

static inline void nvVP9AdaptNonCoef(NVVP9Probs &p, const NVVP9Frame &f, const nvdec_vp9EntropyCounts_t &c) {
    for (unsigned i = 0; i < 4; ++i)
        p.isInter[i] = nvVP9AdaptBin(p.isInter[i], c.intra_inter_count[i]);
    for (unsigned i = 0; i < 5; ++i)
        p.compMode[i] = nvVP9AdaptBin(p.compMode[i], c.comp_inter_count[i]);
    for (unsigned i = 0; i < 5; ++i)
        p.compRef[i] = nvVP9AdaptBin(p.compRef[i], c.comp_ref_count[i]);
    for (unsigned i = 0; i < 5; ++i)
        for (unsigned j = 0; j < 2; ++j)
            p.singleRef[i][j] = nvVP9AdaptBin(p.singleRef[i][j], c.single_ref_count[i][j]);
    for (unsigned i = 0; i < 7; ++i) {
        const uint32_t v[4] = {c.inter_mode_counts[i][1][0],
                               c.inter_mode_counts[i][2][0],
                               c.inter_mode_counts[i][0][0],
                               c.inter_mode_counts[i][2][1]};
        nvVP9AdaptTree(kNVVP9InterModeTree, p.interMode[i], v);
    }
    for (unsigned i = 0; i < 4; ++i)
        nvVP9AdaptTree(kNVVP9IntraModeTree, p.yMode[i], c.sb_ymode_counts[i]);
    for (unsigned i = 0; i < 10; ++i)
        nvVP9AdaptTree(kNVVP9IntraModeTree, p.uvMode[i], c.uv_mode_counts[i]);
    for (unsigned i = 0; i < 16; ++i)
        nvVP9AdaptTree(kNVVP9PartitionTree, p.partition[i], c.partition_counts[i]);
    for (unsigned i = 0; i < 3; ++i)
        p.skip[i] = nvVP9AdaptBin(p.skip[i], c.mbskip_count[i]);
    if (f.interpFilter == kNVVP9Switchable)
        for (unsigned i = 0; i < 4; ++i)
            nvVP9AdaptTree(kNVVP9InterpTree, p.interpFilter[i], c.switchable_interp_counts[i]);
    if (f.txMode == kNVVP9TxSelect) {
        for (unsigned i = 0; i < 2; ++i) {
            nvVP9AdaptTree(kNVVP9Tx8Tree, p.tx8[i], c.tx8x8_count[i]);
            nvVP9AdaptTree(kNVVP9Tx16Tree, p.tx16[i], c.tx16x16_count[i]);
            nvVP9AdaptTree(kNVVP9Tx32Tree, p.tx32[i], c.tx32x32_count[i]);
        }
    }
    const nvdec_nmv_context_counts &m = c.nmvcount;
    nvVP9AdaptTree(kNVVP9MvJointTree, p.mvJoint, m.joints);
    for (unsigned i = 0; i < 2; ++i) {
        p.mvSign[i] = nvVP9AdaptBin(p.mvSign[i], m.sign[i]);
        nvVP9AdaptTree(kNVVP9MvClassTree, p.mvClass[i], m.classes[i]);
        p.mvClass0Bit[i] = nvVP9AdaptBin(p.mvClass0Bit[i], m.class0[i]);
        for (unsigned j = 0; j < 10; ++j)
            p.mvBits[i][j] = nvVP9AdaptBin(p.mvBits[i][j], m.bits[i][j]);
        for (unsigned j = 0; j < 2; ++j)
            nvVP9AdaptTree(kNVVP9MvFrTree, p.mvClass0Fr[i][j], m.class0_fp[i][j]);
        nvVP9AdaptTree(kNVVP9MvFrTree, p.mvFr[i], m.fp[i]);
        if (f.allowHp) {
            p.mvClass0Hp[i] = nvVP9AdaptBin(p.mvClass0Hp[i], m.class0_hp[i]);
            p.mvHp[i] = nvVP9AdaptBin(p.mvHp[i], m.hp[i]);
        }
    }
}

static inline bool nvVP9NeedsCounts(const NVVP9Frame &f) { return !f.errorResilient && !f.parallel && f.refreshContext; }

static inline void nvVP9EndFrame(NVVP9Tracker &st, const NVVP9Frame &f, const nvdec_vp9EntropyCounts_t &counts) {
    const NVVP9Probs &pre = st.ctx[f.contextIdx];
    NVVP9Probs a = pre;
    memcpy(a.tx8, st.fc.tx8, sizeof(a.tx8));
    memcpy(a.tx16, st.fc.tx16, sizeof(a.tx16));
    memcpy(a.tx32, st.fc.tx32, sizeof(a.tx32));
    memcpy(a.skip, st.fc.skip, sizeof(a.skip));
    nvVP9AdaptCoef(a, counts, f.frameIsIntra ? 112 : f.lastFrameType == kNVVP9Key ? 128 : 112);
    if (!f.frameIsIntra) {
        memcpy(a.tx8, pre.tx8, sizeof(a.tx8));
        memcpy(a.tx16, pre.tx16, sizeof(a.tx16));
        memcpy(a.tx32, pre.tx32, sizeof(a.tx32));
        memcpy(a.skip, pre.skip, sizeof(a.skip));
        nvVP9AdaptNonCoef(a, f, counts);
    }
    st.fc = a;
    st.ctx[f.contextIdx] = st.fc;
}

struct NVVideoVp9Upload {
    alignas(256) nvdec_vp9_pic_s pic;
    alignas(256) uint32_t commands[96];
    alignas(256) uint32_t completed;
    alignas(4096) nvdec_status_s status;

    void pack(const NVVP9Frame &f, const NVVP9Tracker &st, const NVVP9Plan &plan, const NVVP9Layout &l, uint32_t streamLen) {
        memset(this, 0, sizeof(*this));
        auto &s = pic;
        const unsigned short stride = static_cast<unsigned short>(l.pitch / l.bps);
        s.stream_len = streamLen;
        s.tileformat = 1;
        s.gob_height = 0;
        s.Vp9BsdCtrlOffset = static_cast<unsigned>(l.fltBsd >> 8);
        unsigned short *ref[3] = {&s.ref0_width, &s.ref1_width, &s.ref2_width};
        for (unsigned i = 0; i < 3; ++i) {
            ref[i][0] = static_cast<unsigned short>(plan.refWidth[i]);
            ref[i][1] = static_cast<unsigned short>(plan.refHeight[i]);
            ref[i][2] = ref[i][3] = stride;
        }
        s.width = static_cast<unsigned short>(f.width);
        s.height = static_cast<unsigned short>(f.height);
        s.framestride[0] = s.framestride[1] = stride;
        s.keyFrame = f.frameType == kNVVP9Key;
        s.prevIsKeyFrame = plan.prevKey;
        s.resolutionChange = plan.resolutionChange;
        s.errorResilient = f.errorResilient;
        s.prevShowFrame = plan.prevShow;
        s.intraOnly = f.intraOnly;
        for (unsigned i = 0; i < 4; ++i)
            s.refFrameSignBias[i] = f.signBias[i];
        s.loopFilterLevel = static_cast<char>(f.lfLevel);
        s.loopFilterSharpness = static_cast<char>(f.lfSharpness);
        s.qpYAc = static_cast<unsigned char>(f.baseQ);
        s.qpYDc = static_cast<char>(f.deltaQYDc);
        s.qpChAc = static_cast<char>(f.deltaQUvAc);
        s.qpChDc = static_cast<char>(f.deltaQUvDc);
        s.lossless = static_cast<char>(f.lossless);
        s.transform_mode = static_cast<char>(f.txMode);
        s.allow_high_precision_mv = static_cast<char>(f.allowHp);
        static constexpr char literalOrder[5] = {1, 0, 2, 3, 4};
        s.mcomp_filter_type = literalOrder[f.interpFilter];
        s.comp_pred_mode = static_cast<char>(f.refMode);
        s.comp_fixed_ref = static_cast<char>(f.compFixedRef);
        s.comp_var_ref[0] = static_cast<char>(f.compVarRef[0]);
        s.comp_var_ref[1] = static_cast<char>(f.compVarRef[1]);
        s.log2_tile_columns = static_cast<char>(f.tileColsLog2);
        s.log2_tile_rows = static_cast<char>(f.tileRowsLog2);
        s.segmentEnabled = f.segEnabled;
        s.segmentMapUpdate = f.segUpdateMap;
        s.segmentMapTemporalUpdate = f.segTemporal;
        s.segmentFeatureMode = st.segAbsDelta;
        for (unsigned i = 0; i < 8; ++i) {
            for (unsigned j = 0; j < 4; ++j) {
                s.segmentFeatureEnable[i][j] = st.segFeatureEnabled[i][j];
                s.segmentFeatureData[i][j] = st.segFeatureData[i][j];
            }
        }
        s.modeRefLfEnabled = static_cast<char>(st.lfDeltaEnabled);
        for (unsigned i = 0; i < 4; ++i)
            s.mbRefLfDelta[i] = st.lfRefDeltas[i];
        for (unsigned i = 0; i < 2; ++i)
            s.mbModeLfDelta[i] = st.lfModeDeltas[i];
        s.v1.Vp9FltAboveOffset = static_cast<unsigned>(l.fltAbove >> 8);
        s.v1.bit_depth = f.bitDepth;
    }

    uint32_t encode(const NVVP9Plan &plan, const NVVP9Layout &l, uint64_t upload, uint64_t stream, uint64_t area, bool intraTop) {
        auto addr = [](uint64_t va) { return static_cast<uint32_t>(va >> 8); };
        const uint64_t done = upload + offsetof(NVVideoVp9Upload, completed);
        uint32_t n = 0;
        auto method = [&](uint32_t offset, uint32_t count) {
            commands[n++] = (1U << 29) | (count << 16) | (4U << 13) | (offset >> 2);
        };
        auto one = [&](uint32_t offset, uint32_t value) {
            method(offset, 1);
            commands[n++] = value;
        };
        one(NVC5B0_SET_APPLICATION_ID, NVC5B0_SET_APPLICATION_ID_ID_VP9);
        one(NVC5B0_SET_CONTROL_PARAMS, NVC5B0_SET_CONTROL_PARAMS_CODEC_TYPE_VP9 | (1U << 4));
        one(NVC5B0_SET_DRV_PIC_SETUP_OFFSET, addr(upload));
        one(NVC5B0_SET_IN_BUF_BASE_OFFSET, addr(stream));
        one(NVC5B0_SET_PICTURE_INDEX, VP9_CURR_FRAME_SFC);
        one(NVC5B0_SET_NVDEC_STATUS_OFFSET, addr(upload + offsetof(NVVideoVp9Upload, status)));
        one(NVC5B0_VP9_SET_PROB_TAB_BUF_OFFSET, addr(area + l.probsOffset));
        one(NVC5B0_VP9_SET_CTX_COUNTER_BUF_OFFSET, addr(area + l.countsOffset));
        one(NVC5B0_VP9_SET_SEGMENT_READ_BUF_OFFSET, addr(area + l.segOffset[plan.segRead]));
        one(NVC5B0_VP9_SET_SEGMENT_WRITE_BUF_OFFSET, addr(area + l.segOffset[plan.segWrite]));
        one(NVC5B0_VP9_SET_TILE_SIZE_BUF_OFFSET, addr(area + l.tilesOffset));
        one(NVC5B0_VP9_SET_COL_MVWRITE_BUF_OFFSET, addr(area + l.mvOffset[plan.mvWrite]));
        one(NVC5B0_VP9_SET_COL_MVREAD_BUF_OFFSET, addr(area + l.mvOffset[plan.mvRead]));
        one(NVC5B0_VP9_SET_FILTER_BUFFER_OFFSET, addr(area + l.filterOffset));
        if (intraTop)
            one(NVC7B0_SET_INTRA_TOP_BUF_OFFSET, addr(area + l.intraOffset));
        const unsigned surfaces[4] = {plan.refSlot[0], plan.refSlot[1], plan.refSlot[2], plan.slot};
        for (unsigned i = 0; i < 4; ++i) {
            one(NVC5B0_SET_PICTURE_LUMA_OFFSET0 + 4 * i, addr(area + surfaces[i] * l.stride));
            one(NVC5B0_SET_PICTURE_CHROMA_OFFSET0 + 4 * i, addr(area + surfaces[i] * l.stride + l.lumaBytes));
        }
        one(NVC5B0_EXECUTE, 0);
        method(NVC5B0_SEMAPHORE_A, 3);
        commands[n++] = static_cast<uint32_t>(done >> 32);
        commands[n++] = static_cast<uint32_t>(done);
        commands[n++] = 1;
        one(NVC5B0_SEMAPHORE_D, 0);
        commands[n++] = (1U << 29) | (5U << 16) | (0x5cU >> 2);
        commands[n++] = static_cast<uint32_t>(done);
        commands[n++] = static_cast<uint32_t>(done >> 32);
        commands[n++] = 1;
        commands[n++] = 0;
        commands[n++] = 3U | (1U << 12);
        return n;
    }
};
static_assert(sizeof(NVVideoVp9Upload) % 4096 == 0 && sizeof(NVVideoVp9Upload) <= 16384);

#endif
