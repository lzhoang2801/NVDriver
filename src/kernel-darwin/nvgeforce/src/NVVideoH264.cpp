//
// NVVideoH264.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoDecode.hpp"
#include "NVGeForce/NVDecPush.hpp"

void NVVideoUpload::pack(const NVH264Picture &p, const NVH264Layout &layout) {
    memset(this, 0, sizeof(*this));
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
    for (unsigned i = 0; i < p.refCount; i++) {
        const auto &r = p.refs[i];
        const bool lt = nvH264IsLongTerm(r);
        auto &d = pic.dpb[nvH264RefEntry(r)];
        d.index = r.slot;
        d.col_idx = r.slot;
        d.state = 3;
        d.is_long_term = lt ? 1U : 0U;
        d.top_field_marking = lt ? 2U : 1U;
        d.bottom_field_marking = lt ? 2U : 1U;
        d.FieldOrderCnt[0] = static_cast<uint32_t>(r.top);
        d.FieldOrderCnt[1] = static_cast<uint32_t>(r.bottom);
        d.FrameIdx = r.frameNum;
    }
    memcpy(slices, p.offsets, p.sliceCount * sizeof(uint32_t));
    slices[p.sliceCount] = range;
}

uint32_t NVVideoUpload::encode(
    const NVH264Picture &p, const NVH264Layout &layout, uint64_t upload, uint64_t dpb, uint32_t frame) {
    const uint64_t coloc = dpb + layout.stride * (p.maxRefs + 1U);
    const uint64_t mbhist = coloc + layout.coloc;
    const uint64_t done = upload + offsetof(NVVideoUpload, completed);
    NVDecPush push(commands);
    push.method(NVC5B0_SET_APPLICATION_ID, 1);
    push.emit(NVC5B0_SET_APPLICATION_ID_ID_H264);
    push.method(NVC5B0_SET_CONTROL_PARAMS, 7);
    push.emit(
        NVC5B0_SET_CONTROL_PARAMS_CODEC_TYPE_H264 | (1U << 4) | (1U << 6) | ((frame % p.maxRefs) << 7) | (1U << 13));
    push.emit(NVDecPush::address(upload));
    push.emit(NVDecPush::address(upload + sizeof(*this)));
    push.emit(frame);
    push.emit(NVDecPush::address(upload + offsetof(NVVideoUpload, slices)));
    push.emit(NVDecPush::address(coloc));
    push.emit(NVDecPush::address(mbhist + layout.mbhist));
    push.method(NVC5B0_SET_NVDEC_STATUS_OFFSET, 1);
    push.emit(NVDecPush::address(upload + offsetof(NVVideoUpload, status)));
    // Error concealment can select an allocated slot outside the current reference list.
    push.method(NVC5B0_SET_PICTURE_LUMA_OFFSET0, 34);
    for (unsigned plane = 0; plane < 2; plane++) {
        for (unsigned i = 0; i < 17; i++) {
            push.emit(i <= p.maxRefs ? NVDecPush::address(dpb + i * layout.stride + plane * layout.luma) : 0);
        }
    }
    push.method(NVC5B0_H264_SET_MBHIST_BUF_OFFSET, 1);
    push.emit(NVDecPush::address(mbhist));
    return push.finish(done);
}
