//
// NVVideoVP9.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoVP9Decode.hpp"
#include "NVGeForce/NVDecPush.hpp"

static unsigned nvVP9TileOffset(unsigned n, unsigned mis, unsigned log2) {
    const unsigned sbs = (mis + 7) >> 3;
    const unsigned o = ((n * sbs) >> log2) << 3;
    return o < mis ? o : mis;
}

void nvVP9TileSizes(const NVVP9FrameParams &f, uint16_t *out) {
    const unsigned miCols = (f.width + 7) >> 3, miRows = (f.height + 7) >> 3;
    unsigned k = 0;
    for (unsigned r = 0; r < (1U << f.tileRowsLog2); ++r) {
        for (unsigned c = 0; c < (1U << f.tileColsLog2); ++c, ++k) {
            const unsigned c0 = nvVP9TileOffset(c, miCols, f.tileColsLog2);
            const unsigned c1 = nvVP9TileOffset(c + 1, miCols, f.tileColsLog2);
            const unsigned r0 = nvVP9TileOffset(r, miRows, f.tileRowsLog2);
            const unsigned r1 = nvVP9TileOffset(r + 1, miRows, f.tileRowsLog2);
            out[2 * k] = static_cast<uint16_t>((c1 - c0 + 7) >> 3);
            out[2 * k + 1] = static_cast<uint16_t>((r1 - r0 + 7) >> 3);
        }
    }
}

void nvVP9ExtendPlane(
    uint8_t *p, unsigned kind, size_t pitch, unsigned w, unsigned h, unsigned aw, unsigned ah, unsigned g) {
    if (!w || !h)
        return;
    if (aw > w) {
        for (unsigned y = 0; y < h; ++y) {
            uint8_t group[4] {};
            for (unsigned k = 0; k < g; ++k)
                group[k] = p[nvVideoGobOffset(kind, static_cast<size_t>(w - 1) * g + k, y, pitch)];
            for (size_t x = static_cast<size_t>(w) * g; x < static_cast<size_t>(aw) * g; ++x)
                p[nvVideoGobOffset(kind, x, y, pitch)] = group[x % g];
        }
    }
    const size_t run = kind == 1 ? 8 : 16;
    for (unsigned y = h; y < ah; ++y)
        for (size_t x = 0; x < static_cast<size_t>(aw) * g; x += run)
            memcpy(p + nvVideoGobOffset(kind, x, y, pitch), p + nvVideoGobOffset(kind, x, h - 1, pitch), run);
}

void NVVideoVp9Upload::pack(const NVVP9Picture &picture, const NVVP9Layout &l, uint32_t streamLen, uint32_t cls) {
    const auto &f = picture.frame;
    const auto &plan = picture.plan;
    const auto &st = picture.filter;
    memset(this, 0, sizeof(*this));
    auto &s = pic;
    s.gptimer_timeout_value = 81000000;
    const unsigned short stride = static_cast<unsigned short>(l.pitch / l.bps);
    s.stream_len = streamLen;
    s.tileformat = 1;
    s.gob_height = 0;
    s.ref0_width = plan.refWidth[0];
    s.ref0_height = plan.refHeight[0];
    s.ref0_stride[0] = s.ref0_stride[1] = stride;
    s.ref1_width = plan.refWidth[1];
    s.ref1_height = plan.refHeight[1];
    s.ref1_stride[0] = s.ref1_stride[1] = stride;
    s.ref2_width = plan.refWidth[2];
    s.ref2_height = plan.refHeight[2];
    s.ref2_stride[0] = s.ref2_stride[1] = stride;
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
    s.v1.bit_depth = picture.bitDepth;
    if (nvVideoNeedsCfScratch(cls)) {
        const uint32_t edges = f.tileColsLog2 ? (1U << f.tileColsLog2) - 1 : 1;
        const uint32_t height = (f.height + 63U) & ~63U;
        s.Vp9BsdCtrlOffset = (48 * edges * height) >> 8;
        s.v1.Vp9FltAboveOffset = s.Vp9BsdCtrlOffset + ((16 * edges * (height / 4)) >> 8);
        auto *bytes = reinterpret_cast<uint8_t *>(&pic);
        bytes[0x43] = nvVideoFormat(l.bps);
        bytes[0xeb] = (bytes[0xeb] & 0xf0) | nvVideoPlaneKinds(l.bps);
        scratchSplit = (((2U * f.width + 126) & 0x3ff80) + 511) >> 8;
        if (nvVideoNeedsD1Extension(cls))
            extension = kNVDecD1Extension;
    } else {
        s.Vp9BsdCtrlOffset = static_cast<unsigned>(l.fltBsd >> 8);
        s.v1.Vp9FltAboveOffset = static_cast<unsigned>(l.fltAbove >> 8);
    }
}

uint32_t NVVideoVp9Upload::encode(
    const NVVP9Plan &plan, const NVVP9Layout &l, uint64_t upload, uint64_t stream, uint64_t area, uint32_t cls) {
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
    if (nvVideoNeedsCfScratch(cls))
        push.write(kNVDecSetScratchOffset, NVDecPush::address(area + l.filterOffset + l.filterBytes));
    if (nvVideoNeedsIntraTop(cls))
        push.write(NVC7B0_SET_INTRA_TOP_BUF_OFFSET, NVDecPush::address(area + l.intraOffset));
    const unsigned surfaces[4] {plan.refSlot[0], plan.refSlot[1], plan.refSlot[2], plan.slot};
    for (unsigned i = 0; i < 4; ++i) {
        push.write(NVC5B0_SET_PICTURE_LUMA_OFFSET0 + 4 * i, NVDecPush::address(area + surfaces[i] * l.stride));
        push.write(NVC5B0_SET_PICTURE_CHROMA_OFFSET0 + 4 * i,
                   NVDecPush::address(area + surfaces[i] * l.stride + l.lumaBytes));
    }
    return push.finish(done);
}
