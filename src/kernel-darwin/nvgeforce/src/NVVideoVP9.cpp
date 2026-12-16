//
// NVVideoVP9.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoVP9Decode.hpp"
#include "NVGeForce/NVDecPush.hpp"

void NVVideoVp9Upload::pack(
    const NVVP9Frame &f, const NVVP9FrameState &st, const NVVP9Plan &plan, const NVVP9Layout &l, uint32_t streamLen) {
    memset(this, 0, sizeof(*this));
    auto &s = pic;
    s.gptimer_timeout_value = 81000000;
    const unsigned short stride = static_cast<unsigned short>(l.pitch / l.bps);
    s.stream_len = streamLen;
    s.tileformat = 1;
    s.gob_height = 0;
    s.Vp9BsdCtrlOffset = static_cast<unsigned>(l.fltBsd >> 8);
    unsigned short *ref[3] {&s.ref0_width, &s.ref1_width, &s.ref2_width};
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
    static constexpr char literalOrder[5] {1, 0, 2, 3, 4};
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

uint32_t NVVideoVp9Upload::encode(
    const NVVP9Plan &plan, const NVVP9Layout &l, uint64_t upload, uint64_t stream, uint64_t area, bool intraTop) {
    const uint64_t done = upload + offsetof(NVVideoVp9Upload, completed);
    NVDecPush push(commands);
    push.write(NVC5B0_SET_APPLICATION_ID, NVC5B0_SET_APPLICATION_ID_ID_VP9);
    push.write(NVC5B0_SET_CONTROL_PARAMS, NVC5B0_SET_CONTROL_PARAMS_CODEC_TYPE_VP9 | (1U << 4));
    push.write(NVC5B0_SET_DRV_PIC_SETUP_OFFSET, NVDecPush::address(upload));
    push.write(NVC5B0_SET_IN_BUF_BASE_OFFSET, NVDecPush::address(stream));
    push.write(NVC5B0_SET_PICTURE_INDEX, VP9_CURR_FRAME_SFC);
    push.write(NVC5B0_SET_NVDEC_STATUS_OFFSET, NVDecPush::address(upload + offsetof(NVVideoVp9Upload, status)));
    push.write(NVC5B0_VP9_SET_PROB_TAB_BUF_OFFSET, NVDecPush::address(area + l.probsOffset));
    push.write(NVC5B0_VP9_SET_CTX_COUNTER_BUF_OFFSET, NVDecPush::address(area + l.countsOffset));
    push.write(NVC5B0_VP9_SET_SEGMENT_READ_BUF_OFFSET, NVDecPush::address(area + l.segOffset[plan.segRead]));
    push.write(NVC5B0_VP9_SET_SEGMENT_WRITE_BUF_OFFSET, NVDecPush::address(area + l.segOffset[plan.segWrite]));
    push.write(NVC5B0_VP9_SET_TILE_SIZE_BUF_OFFSET, NVDecPush::address(area + l.tilesOffset));
    push.write(NVC5B0_VP9_SET_COL_MVWRITE_BUF_OFFSET, NVDecPush::address(area + l.mvOffset[plan.mvWrite]));
    push.write(NVC5B0_VP9_SET_COL_MVREAD_BUF_OFFSET, NVDecPush::address(area + l.mvOffset[plan.mvRead]));
    push.write(NVC5B0_VP9_SET_FILTER_BUFFER_OFFSET, NVDecPush::address(area + l.filterOffset));
    if (intraTop)
        push.write(NVC7B0_SET_INTRA_TOP_BUF_OFFSET, NVDecPush::address(area + l.intraOffset));
    const unsigned surfaces[4] {plan.refSlot[0], plan.refSlot[1], plan.refSlot[2], plan.slot};
    for (unsigned i = 0; i < 4; ++i) {
        push.write(NVC5B0_SET_PICTURE_LUMA_OFFSET0 + 4 * i, NVDecPush::address(area + surfaces[i] * l.stride));
        push.write(NVC5B0_SET_PICTURE_CHROMA_OFFSET0 + 4 * i,
                   NVDecPush::address(area + surfaces[i] * l.stride + l.lumaBytes));
    }
    return push.finish(done);
}
