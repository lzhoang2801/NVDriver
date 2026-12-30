//
// NVVideoH264.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoDecode.hpp"
#include "NVGeForce/NVDecPush.hpp"
#include <nvidia/classes/clc7b0.h>

static unsigned fallbackSlot(const NVH264Picture &p) {
    unsigned slot = 0, best = UINT16_MAX + 1U;
    for (unsigned i = 0; i < p.refCount; ++i) {
        const auto &r = p.refs[i];
        if (r.nonExisting)
            continue;
        // Prefer the closest preceding FrameIdx without wrapping. The first reference wins ties.
        const unsigned distance = r.frameIdx < p.frameNum ? p.frameNum - r.frameIdx : UINT16_MAX;
        if (distance < best) {
            best = distance;
            slot = r.slot;
        }
    }
    return slot;
}

static unsigned gapSlot(const NVH264App8 &s, uint32_t top, unsigned fallback) {
    // A gap has no decoded surface. Equal top-field distances select the later DPB row.
    unsigned best = INT16_MAX;
    for (const auto &d : s.dpb) {
        if (!d.state || d.not_existing)
            continue;
        const uint32_t delta = d.FieldOrderCnt[0] - top;
        const uint32_t distance = delta > INT32_MAX ? 0U - delta : delta;
        if (distance <= best) {
            best = distance;
            fallback = d.index;
        }
    }
    return fallback;
}

static unsigned concealmentSlot(const NVH264App8 &s, unsigned current) {
    for (const auto &d : s.dpb) {
        if (d.state && !d.not_existing && d.index != current)
            return d.index < 16 ? d.index : 0;
    }
    return 0;
}

static int32_t pictureOrder(int32_t top, int32_t bottom) { return top < bottom ? top : bottom; }

enum class NVH264List { P, B0, B1 };

static bool precedes(const NVH264Reference &a, const NVH264Reference &b, const NVH264Picture &p, NVH264List list) {
    if (a.longTerm != b.longTerm)
        return b.longTerm;
    if (a.longTerm)
        return a.frameIdx < b.frameIdx;
    if (list == NVH264List::P) {
        // A short-term FrameNum above the current one wrapped into the previous cycle.
        if ((a.frameIdx > p.frameNum) != (b.frameIdx > p.frameNum))
            return a.frameIdx <= p.frameNum;
        return a.frameIdx > b.frameIdx;
    }
    const auto x = pictureOrder(a.top, a.bottom), y = pictureOrder(b.top, b.bottom);
    const auto current = pictureOrder(p.top, p.bottom);
    if ((x <= current) != (y <= current))
        return list == NVH264List::B0 ? x <= current : x > current;
    return x <= current ? x > y : x < y;
}

static void referenceList(uint8_t (&indices)[32], const NVH264Picture &p, NVH264List list) {
    memset(indices, 0x1f, sizeof(indices));
    unsigned count = 0;
    for (uint8_t i = 0; i < p.refCount; ++i) {
        const auto &r = p.refs[i];
        if (list != NVH264List::P && !p.pocType && !r.longTerm && r.nonExisting)
            continue;
        unsigned j = count++;
        while (j && precedes(r, p.refs[indices[j - 1]], p, list)) {
            indices[j] = indices[j - 1];
            --j;
        }
        indices[j] = i;
    }
    for (unsigned i = 0; i < count; ++i)
        indices[i] = p.refs[indices[i]].entry;
}

static void packApp8(NVH264App8 &s, const NVH264Picture &p, const NVH264Layout &layout, uint32_t cls) {
    const bool cf = nvVideoNeedsCfScratch(cls);
    const uint32_t w = p.widthMB, h = p.heightMB;
    const unsigned fallback = fallbackSlot(p);
    for (auto &d : s.dpb) {
        if (!d.state)
            d.index = d.col_idx = fallback;
        else if (d.not_existing)
            d.index = d.col_idx = gapSlot(s, d.FieldOrderCnt[0], fallback);
    }
    referenceList(s.pList, p, NVH264List::P);
    referenceList(s.bList0, p, NVH264List::B0);
    referenceList(s.bList1, p, NVH264List::B1);
    if (s.bList1[1] != 0x1f && !memcmp(s.bList0, s.bList1, sizeof(s.bList0))) {
        s.bList1[0] = s.bList0[1];
        s.bList1[1] = s.bList0[0];
    }
    memset(s.mvc, 0x1f, sizeof(s.mvc));
    // At most 256 by 256 macroblocks, below the timer saturation threshold.
    s.timeout = 10000 * (w * h < 8100 ? 8100 : w * h);
    s.streamBytes = p.offsets[p.sliceCount];
    s.planeKinds = cf ? nvVideoPlaneKinds(1) << 14 : 0;
    s.surface = 0x40400U | p.slot | (p.slot << 5);
    s.lumaStride = layout.pitch / 16 | (cf ? 0xffff0000U : 0);
    s.chromaStride = layout.pitch / 16;
    s.dimensions = 8 | (8 << 4) | (w << 8) | (h << 18) | (1U << 28);
    const uint64_t params = p.logFrame |
                            (p.logPoc << 4) |
                            (p.pocType << 8) |
                            (p.maxRefs << 11) |
                            (p.defaultL0 << 16) |
                            (p.defaultL1 << 21) |
                            ((p.chromaQP & 31ULL) << 26) |
                            ((p.secondChromaQP & 31ULL) << 31) |
                            ((p.initQP & 127ULL) << 36) |
                            (uint64_t(p.bottomPoc) << 43) |
                            (uint64_t(p.deblocking) << 44) |
                            (uint64_t(p.transform8x8) << 46) |
                            (uint64_t(p.constrained) << 47) |
                            (uint64_t(p.entropy) << 48) |
                            (uint64_t(p.weightedPred) << 49) |
                            (uint64_t(p.weightedBipred) << 50) |
                            (uint64_t(p.direct8x8) << 62) |
                            (1ULL << 63);
    memcpy(s.parameters, &params, sizeof(params));
    const bool full = !p.direct8x8;
    s.coloc = static_cast<uint16_t>(((w * (full ? 128 : 32) + 255) >> 8) | (full << 10));
    s.frameNum = p.frameNum;
    s.flags = (p.reference << 3) | (p.intra << 4);
    s.top = p.top;
    s.bottom = p.bottom;
    if (nvVideoNeedsD1Extension(cls))
        memcpy(s.extension, &kNVDecD1Extension, sizeof(s.extension));
    if (cf)
        s.scratchSplit = (((32 * w + 126) & 0xff80) + 319) >> 8;
    memset(s.scaling, 16, sizeof(s.scaling));
}

void NVVideoUpload::pack(const NVH264Picture &p, const NVH264Layout &layout, uint32_t cls) {
    memset(this, 0, sizeof(*this));
    const bool modern = nvVideoUsesNewH264(cls);
    auto &rows = modern ? app8.dpb : pic.dpb;
    for (unsigned i = 0; i < p.refCount; i++) {
        const auto &r = p.refs[i];
        auto &d = rows[r.entry];
        d.index = r.slot;
        d.col_idx = r.slot;
        d.state = 3;
        d.is_long_term = r.longTerm;
        d.not_existing = r.nonExisting;
        d.top_field_marking = d.bottom_field_marking = r.longTerm ? 2 : 1;
        d.FieldOrderCnt[0] = static_cast<uint32_t>(r.top);
        d.FieldOrderCnt[1] = static_cast<uint32_t>(r.bottom);
        d.FrameIdx = r.frameIdx;
    }
    if (modern) {
        packApp8(app8, p, layout, cls);
        return;
    }
    for (unsigned i = 0; i < 16; i += 8) {
        pic.eos[i + 2] = 1;
        pic.eos[i + 3] = 11;
    }
    pic.explicitEOSPresentFlag = 1;
    pic.gptimer_timeout_value = 81000000;
    pic.slice_count = p.sliceCount;
    const uint32_t range = NVH264Layout::align(p.offsets[p.sliceCount], 256);
    pic.stream_len = range + sizeof(pic.eos);
    pic.mbhist_buffer_size = layout.mbhist;
    pic.log2_max_pic_order_cnt_lsb_minus4 = p.logPoc;
    pic.frame_mbs_only_flag = 1;
    pic.PicWidthInMbs = p.widthMB;
    pic.FrameHeightInMbs = p.heightMB;
    pic.tileFormat = 1;
    pic.entropy_coding_mode_flag = p.entropy;
    pic.pic_order_present_flag = p.bottomPoc;
    pic.num_ref_idx_l0_active_minus1 = p.defaultL0;
    pic.num_ref_idx_l1_active_minus1 = p.defaultL1;
    pic.deblocking_filter_control_present_flag = p.deblocking;
    pic.transform_8x8_mode_flag = p.transform8x8;
    pic.pitch_luma = layout.pitch;
    pic.pitch_chroma = layout.pitch;
    pic.luma_bot_offset = 16U * p.widthMB;
    pic.chroma_bot_offset = layout.pitch / 2;
    pic.HistBufferSize = layout.history >> 8;
    pic.direct_8x8_inference_flag = p.direct8x8;
    pic.weighted_pred_flag = p.weightedPred;
    pic.constrained_intra_pred_flag = p.constrained;
    pic.ref_pic_flag = p.reference;
    pic.log2_max_frame_num_minus4 = p.logFrame;
    pic.chroma_format_idc = 1;
    pic.pic_order_cnt_type = p.pocType;
    pic.pic_init_qp_minus26 = p.initQP;
    pic.chroma_qp_index_offset = p.chromaQP;
    pic.second_chroma_qp_index_offset = p.secondChromaQP;
    pic.weighted_bipred_idc = p.weightedBipred;
    pic.frame_num = p.frameNum;
    pic.CurrFieldOrderCnt[0] = p.top;
    pic.CurrFieldOrderCnt[1] = p.bottom;
    pic.CurrPicIdx = p.slot;
    pic.CurrColIdx = p.slot;
    memset(pic.WeightScale, 16, sizeof(pic.WeightScale));
    memset(pic.WeightScale8x8, 16, sizeof(pic.WeightScale8x8));
    memcpy(slices, p.offsets, p.sliceCount * sizeof(uint32_t));
    slices[p.sliceCount] = range;
}

uint32_t NVVideoUpload::encode(
    const NVH264Picture &p, const NVH264Layout &layout, uint64_t upload, uint64_t dpb, uint32_t frame, uint32_t cls) {
    const uint64_t coloc = dpb + layout.stride * (p.maxRefs + 1U);
    const uint64_t filter = coloc + layout.coloc;
    const uint64_t done = upload + offsetof(NVVideoUpload, completed);
    NVDecPush push(commands);
    const bool modern = nvVideoUsesNewH264(cls);
    const unsigned ec = modern ? concealmentSlot(app8, p.slot) : frame % p.maxRefs;
    push.write(NVC5B0_SET_APPLICATION_ID,
               modern ? NVC7B0_SET_APPLICATION_ID_ID_NEW_H264 : NVC5B0_SET_APPLICATION_ID_ID_H264);
    push.method(NVC5B0_SET_CONTROL_PARAMS, modern ? 4 : 7);
    push.emit(NVC5B0_SET_CONTROL_PARAMS_CODEC_TYPE_H264 |
              (1U << 4) |
              (1U << 6) |
              (ec << 7) |
              (1U << 13) |
              (modern ? (1U << 16) | (1U << 18) : 0));
    push.emit(NVDecPush::address(upload));
    push.emit(NVDecPush::address(upload + sizeof(*this)));
    push.emit(frame);
    if (modern) {
        push.write(NVC5B0_SET_COLOC_DATA_OFFSET, NVDecPush::address(coloc));
    } else {
        push.emit(NVDecPush::address(upload + offsetof(NVVideoUpload, slices)));
        push.emit(NVDecPush::address(coloc));
        push.emit(NVDecPush::address(filter + layout.mbhist));
    }
    push.method(NVC5B0_SET_NVDEC_STATUS_OFFSET, 1);
    push.emit(NVDecPush::address(upload + offsetof(NVVideoUpload, status)));
    // Error concealment can select an allocated slot outside the current reference list.
    push.method(NVC5B0_SET_PICTURE_LUMA_OFFSET0, 34);
    for (unsigned plane = 0; plane < 2; plane++) {
        for (unsigned i = 0; i < 17; i++) {
            push.emit(i <= p.maxRefs ? NVDecPush::address(dpb + i * layout.stride + plane * layout.luma) : 0);
        }
    }
    if (modern) {
        push.write(NVC7B0_SET_INTRA_TOP_BUF_OFFSET, NVDecPush::address(filter + layout.intraOffset));
        push.write(NVC7B0_SET_FILTER_BUFFER_OFFSET, NVDecPush::address(filter));
        if (nvVideoNeedsCfScratch(cls))
            push.write(kNVDecSetScratchOffset, NVDecPush::address(filter + layout.scratchOffset));
        push.write(NVC7B0_H264_SET_SCALING_LIST_OFFSET, NVDecPush::address(upload + offsetof(NVH264App8, scaling)));
    } else {
        push.write(NVC5B0_H264_SET_MBHIST_BUF_OFFSET, NVDecPush::address(filter));
    }
    return push.finish(done);
}
