//
// NVVideoAV1.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoAV1.hpp"
#include "NVGeForce/NVDecPush.hpp"
#include <nvidia/classes/clc7b0.h>
#include <nvidia/classes/clc9b0.h>

static_assert(NVC7B0_SET_CONTROL_PARAMS_CODEC_TYPE_AV1 == NVC9B0_SET_CONTROL_PARAMS_CODEC_TYPE_AV1);
static_assert(NVC7B0_AV1_SET_PROB_TAB_READ_BUF_OFFSET == NVC9B0_AV1_SET_PROB_TAB_READ_BUF_OFFSET);
static_assert(NVC7B0_AV1_SET_FILM_GRAIN_BUF_OFFSET == NVC9B0_AV1_SET_FILM_GRAIN_BUF_OFFSET);

static inline uint16_t calcSuperresStep(uint32_t downW, uint32_t upW, uint16_t &initSubpel) {
    if (!upW || downW == upW) {
        initSubpel = 0;
        return 1U << 14;
    }
    const int64_t step = ((static_cast<int64_t>(downW) << 14) + (upW / 2)) / upW;
    const int64_t err = static_cast<int64_t>(upW) * step - (static_cast<int64_t>(downW) << 14);
    // AV1 Spec 7.16 / libaom av1_upscale_normative_rows: RS_SCALE_EXTRA_BITS = 14 - 6 = 8 -> + (1 << 7)
    const int64_t init =
        ((-((static_cast<int64_t>(upW) - downW) << 13) + (upW / 2)) / upW + (1LL << 7) - (err / 2)) & 0x3FFFLL;
    initSubpel = static_cast<uint16_t>(init);
    return static_cast<uint16_t>(step);
}

void NVVideoAv1Upload::pack(const NVAV1Frame &f,
                            const NVAV1TrackerState &st,
                            const NVAV1Plan &plan,
                            const NVAV1Layout &l,
                            NVAV1GrainScratch &grainScratch,
                            uint32_t cls) {
    memset(this, 0, sizeof(*this));
    const auto &seq = st.seq;
    auto &s = pic;

    s.stream_len = f.totalTileBytes;

    s.use_128x128_superblock = seq.use128x128Sb;
    s.chroma_format = 1U; // 1: 4:2:0
    s.bit_depth = seq.bitDepth;
    s.enable_filter_intra = seq.enableFilterIntra;
    s.enable_intra_edge_filter = seq.enableIntraEdgeFilter;
    s.enable_interintra_compound = seq.enableInterintraCompound;
    s.enable_masked_compound = seq.enableMaskedCompound;
    s.enable_dual_filter = seq.enableDualFilter;
    s.enable_jnt_comp = seq.enableJntComp;
    s.enable_cdef = seq.enableCdef;
    s.enable_fgs = plan.applyGrain;

    s.frame_type = f.frameType;
    s.show_frame = f.showFrame;
    s.disable_cdf_update = f.disableCdfUpdate;
    s.allow_screen_content_tools = f.allowScreenContentTools;
    s.cur_frame_force_integer_mv = f.forceIntegerMv;
    s.scale_denom_minus9 = f.useSuperres ? static_cast<unsigned>(f.superresDenom - 9U) : 0U;
    s.allow_intrabc = f.allowIntrabc;
    s.allow_high_precision_mv = f.allowHighPrecisionMv;
    s.interp_filter = f.interpFilter;
    s.switchable_motion_mode = f.isMotionModeSwitchable;
    s.use_ref_frame_mvs = f.useRefFrameMvs;
    s.refresh_frame_context = !f.disableFrameEndUpdateCdf;
    s.delta_q_present_flag = f.deltaQPresent;
    s.delta_q_res = f.deltaQRes;
    s.delta_lf_present_flag = f.deltaLfPresent;
    s.delta_lf_res = f.deltaLfRes;
    s.delta_lf_multi = f.deltaLfMulti;
    s.coded_lossless = f.codedLossless;
    s.tile_enabled = (f.tileCount > 1) ? 1U : 0U;
    s.superres_is_scaled = f.useSuperres;

    s.tile_cols = f.tileCols;
    s.tile_rows = f.tileRows;
    s.context_update_tile_id = f.contextUpdateTileId;

    s.cdef_damping_minus_3 = f.cdefDampingMinus3;
    s.cdef_bits = f.cdefBits;
    // NVDEC AV1 frame_tx_mode encoding: 0=ONLY4x4, 3=LARGEST, 4=SELECT
    s.frame_tx_mode = (f.txMode == 0) ? 0U : ((f.txMode == 1) ? 3U : 4U);
    s.frame_reference_mode = f.referenceSelect ? 2U : 0U;
    s.skip_mode_flag = f.skipModePresent;
    s.skip_ref0 = f.skipModeFrame[0];
    s.skip_ref1 = f.skipModeFrame[1];
    s.allow_warp = f.allowWarpedMotion;
    s.reduced_tx_set_used = f.reducedTxSet;
    s.ref_scaling_enable = plan.refScaling;

    s.superres_upscaled_width = static_cast<unsigned short>(f.upscaledWidth);
    uint16_t initLuma = 0, initChroma = 0;
    s.superres_luma_step = calcSuperresStep(f.width, f.upscaledWidth, initLuma);
    s.superres_chroma_step = calcSuperresStep((f.width + 1U) >> 1, (f.upscaledWidth + 1U) >> 1, initChroma);
    s.superres_init_luma_subpel_x = initLuma;
    s.superres_init_chroma_subpel_x = initChroma;

    s.base_qindex = f.baseQIdx;
    s.y_dc_delta_q = f.deltaQYDc;
    s.u_dc_delta_q = f.deltaQUDc;
    s.v_dc_delta_q = f.deltaQVDc;
    s.u_ac_delta_q = f.deltaQUAc;
    s.v_ac_delta_q = f.deltaQVAc;
    s.qm_y = f.qmY;
    s.qm_u = f.qmU;
    s.qm_v = f.qmV;

    // CDEF strengths (packed 4-bit primary, 2-bit secondary)
    unsigned int yPri = 0, uvPri = 0, ySec = 0, uvSec = 0;
    for (unsigned i = 0; i < 8; ++i) {
        yPri |= static_cast<unsigned int>(f.cdefYPri[i] & 0x0FU) << (4U * i);
        uvPri |= static_cast<unsigned int>(f.cdefUvPri[i] & 0x0FU) << (4U * i);
        ySec |= static_cast<unsigned int>(f.cdefYSec[i] & 0x03U) << (2U * i);
        uvSec |= static_cast<unsigned int>(f.cdefUvSec[i] & 0x03U) << (2U * i);
    }
    s.cdef_y_pri_strength = yPri;
    s.cdef_uv_pri_strength = uvPri;
    s.cdef_y_sec_strength = ySec;
    s.cdef_uv_sec_strength = uvSec;

    s.segment_enabled = f.segEnabled;
    s.segment_update_map = f.segUpdateMap;
    s.segment_temporal_update = f.segTemporalUpdate;
    s.last_active_segid = f.lastActiveSegId;
    s.segid_preskip = f.segIdPreSkip;
    s.prevsegid_flag = plan.prevSegValid;
    uint8_t quantSign = 0;
    for (unsigned i = 0; i < 8; ++i) {
        for (unsigned j = 0; j < 8; ++j) {
            if (f.segFeatureEnabled[i][j]) {
                if (j == 0 && f.segFeatureData[i][0] < 0) {
                    // NVDEC reads segment_feature_data[i][0] as 8-bit unsigned magnitude + segment_quant_sign bit i.
                    s.segment_feature_data[i][0] = static_cast<short>(-f.segFeatureData[i][0]);
                    quantSign |= static_cast<uint8_t>(1U << i);
                } else if (j == 5) {
                    // NVDEC reserves zero for an inactive segment reference.
                    s.segment_feature_data[i][j] =
                        f.frameType == kNVAV1KeyFrame ? 0 : static_cast<short>(f.segFeatureData[i][j] + 1);
                } else {
                    s.segment_feature_data[i][j] = f.segFeatureData[i][j];
                }
            } else {
                s.segment_feature_data[i][j] = 0;
            }
        }
    }
    s.segment_quant_sign = quantSign;

    s.filter_level[0] = f.lfLevel[0];
    s.filter_level[1] = f.lfLevel[1];
    s.filter_level_u = f.lfLevel[2];
    s.filter_level_v = f.lfLevel[3];
    s.lf_sharpness_level = f.lfSharpness;
    if (f.lfDeltaEnabled) {
        for (unsigned i = 0; i < 8; ++i)
            s.lf_ref_deltas[i] = f.lfRefDeltas[i];
        s.lf_mode_deltas[0] = f.lfModeDeltas[0];
        s.lf_mode_deltas[1] = f.lfModeDeltas[1];
    }

    s.lr_type = static_cast<unsigned char>((f.lrType[0] & 3U) | ((f.lrType[1] & 3U) << 2) | ((f.lrType[2] & 3U) << 4));
    s.lr_unit_size = static_cast<unsigned char>(
        (f.lrUnitSize[0] & 3U) | ((f.lrUnitSize[1] & 3U) << 2) | ((f.lrUnitSize[2] & 3U) << 4));

    // Strides use 16-byte units. Index 8 is the output and indices 0..6 are LAST..ALTREF.
    const unsigned short stride16 = static_cast<unsigned short>(l.pitch >> 4);
    s.current_frame.width = static_cast<unsigned short>(f.width);
    s.current_frame.height = static_cast<unsigned short>(f.height);
    s.current_frame.stride[0] = stride16;
    s.current_frame.stride[1] = stride16;
    s.current_frame.frame_buffer_idx = 8U;

    for (unsigned i = 0; i < 7; ++i) {
        auto &r = s.ref_frame[i];
        r.info.width = static_cast<unsigned short>(plan.refWidth[i]);
        r.info.height = static_cast<unsigned short>(plan.refHeight[i]);
        r.info.stride[0] = stride16;
        r.info.stride[1] = stride16;
        r.info.frame_buffer_idx = i;
        const uint32_t rw = plan.refWidth[i] ? plan.refWidth[i] : f.width;
        const uint32_t rh = plan.refHeight[i] ? plan.refHeight[i] : f.height;
        r.sf.x_scale_fp = static_cast<short>(((static_cast<uint64_t>(rw) << 14) + (f.width / 2U)) / f.width);
        r.sf.y_scale_fp = static_cast<short>(((static_cast<uint64_t>(rh) << 14) + (f.height / 2U)) / f.height);
        r.sign_bias = plan.refSignBias[i];
        r.wmtype = f.gmType[i];
        r.frame_off = plan.refFrameOff[i];
        r.roffset = plan.refROffset[i];

        // Global motion buffer: 32 bytes per reference (wmmat[0..5] + 4x int16 shear params)
        for (unsigned k = 0; k < 6; ++k)
            globalModel[i][k] = f.gmParams[i][k];
        globalModel[i][6] = static_cast<int32_t>(static_cast<uint16_t>(f.gmShear[i][0])) |
                            (static_cast<int32_t>(static_cast<uint16_t>(f.gmShear[i][1])) << 16);
        globalModel[i][7] = static_cast<int32_t>(static_cast<uint16_t>(f.gmShear[i][2])) |
                            (static_cast<int32_t>(static_cast<uint16_t>(f.gmShear[i][3])) << 16);
    }

    // MFMV temporal motion field projection (mf*_type is 1-based: LAST=1..ALTREF=7)
    s.use_temporal0_mvs = plan.useTemporalMvs[0];
    s.use_temporal1_mvs = plan.useTemporalMvs[1];
    s.use_temporal2_mvs = plan.useTemporalMvs[2];
    s.mf1_type = plan.mfType[0];
    s.mf2_type = plan.mfType[1];
    s.mf3_type = plan.mfType[2];
    for (unsigned k = 0; k < 3; ++k) {
        for (unsigned r = 0; r < 7; ++r) {
            s.mfmv_offset[k][r] = plan.mfmvOffset[k][r];
            s.mfmv_side[k][r] = plan.mfmvSide[k][r];
        }
    }

    s.tileformat = 1U; // KBL (16Bx2)
    s.gob_height = 0U; // GOB_2
    s.Av1FltTopOffset = static_cast<unsigned int>(l.fltTopOff >> 8);
    s.Av1FltVertOffset = static_cast<unsigned int>(l.fltVertOff >> 8);
    s.Av1CdefVertOffset = static_cast<unsigned int>(l.cdefVertOff >> 8);
    s.Av1LrVertOffset = static_cast<unsigned int>(l.lrVertOff >> 8);
    s.Av1HusVertOffset = static_cast<unsigned int>(l.husVertOff >> 8);
    s.Av1FgsVertOffset = static_cast<unsigned int>(l.fgsVertOff >> 8);

    if (nvVideoNeedsCfScratch(cls)) {
        auto *bytes = reinterpret_cast<uint8_t *>(&pic);
        memset(bytes + 0x54, 0xff, sizeof(uint16_t));
        uint32_t format;
        memcpy(&format, bytes + 0x238, sizeof(format));
        format = (format & ~0x01ff8000U) | (nvVideoPlaneKinds(l.bps) << 15) | (nvVideoFormat(l.bps) << 19);
        memcpy(bytes + 0x238, &format, sizeof(format));
        scratchOffset = l.scratchSplit >> 8;
        if (nvVideoNeedsD1Extension(cls))
            memcpy(extension, &kNVDecD1Extension, sizeof(extension));
    }

    for (unsigned row = 0, idx = 0; row < f.tileRows; ++row) {
        for (unsigned col = 0; col < f.tileCols; ++col, ++idx) {
            if (idx >= AV1_MAX_TILES)
                break;
            auto &e = tileInfo[idx];
            const uint32_t tStart = f.tileStart[idx];
            const uint32_t tEnd = tStart + f.tileSize[idx];
            e.width_in_sb = static_cast<uint8_t>(f.tileColWidthSb[col]);
            e.height_in_sb = static_cast<uint8_t>(f.tileRowHeightSb[row]);
            memcpy(&e.tile_start_b0, &tStart, sizeof(tStart));
            memcpy(&e.tile_end_b0, &tEnd, sizeof(tEnd));
        }
    }

    if (plan.useDefaultCdf)
        nvAV1FillDefaultProbs(probInit, f.baseQIdx);

    if (plan.applyGrain) {
        const auto &fg = f.filmGrain;
        s.fgs_cfg.apply_grain = 1;
        s.fgs_cfg.overlap_flag = fg.overlapFlag;
        s.fgs_cfg.clip_to_restricted_range = fg.clipToRestrictedRange;
        s.fgs_cfg.chroma_scaling_from_luma = fg.chromaScalingFromLuma;
        s.fgs_cfg.num_y_points_b = fg.numYPoints ? 1 : 0;
        s.fgs_cfg.num_cb_points_b = fg.numCbPoints ? 1 : 0;
        s.fgs_cfg.num_cr_points_b = fg.numCrPoints ? 1 : 0;
        s.fgs_cfg.scaling_shift = static_cast<unsigned short>(fg.grainScalingMinus8 + 8U);
        s.fgs_cfg.sw_random_seed = fg.grainSeed;
        if (fg.chromaScalingFromLuma) {
            s.fgs_cfg.cb_luma_mult = 64;
            s.fgs_cfg.cr_luma_mult = 64;
        } else {
            s.fgs_cfg.cb_offset = static_cast<short>(static_cast<int>(fg.cbOffset) - 256);
            s.fgs_cfg.cr_offset = static_cast<short>(static_cast<int>(fg.crOffset) - 256);
            s.fgs_cfg.cb_mult = static_cast<char>(static_cast<int>(fg.cbMult) - 128);
            s.fgs_cfg.cb_luma_mult = static_cast<char>(static_cast<int>(fg.cbLumaMult) - 128);
            s.fgs_cfg.cr_mult = static_cast<char>(static_cast<int>(fg.crMult) - 128);
            s.fgs_cfg.cr_luma_mult = static_cast<char>(static_cast<int>(fg.crLumaMult) - 128);
        }
        nvAV1GenerateFilmGrain(fg, seq.bitDepth, filmGrain, grainScratch);
    }
}

uint32_t NVVideoAv1Upload::encode(
    const NVAV1Plan &plan, const NVAV1Layout &l, uint64_t upload, uint64_t stream, uint64_t area, uint32_t cls) {
    const uint64_t done = upload + offsetof(NVVideoAv1Upload, completed);
    NVDecPush push(commands);
    push.write(NVC9B0_SET_APPLICATION_ID, NVC9B0_SET_APPLICATION_ID_ID_AVD);
    constexpr uint32_t timersAndErrorReport = (1U << 4) | (1U << 5) | (1U << 13);
    push.write(NVC9B0_SET_CONTROL_PARAMS, NVC9B0_SET_CONTROL_PARAMS_CODEC_TYPE_AV1 | timersAndErrorReport);
    push.write(NVC9B0_SET_DRV_PIC_SETUP_OFFSET, NVDecPush::address(upload));
    push.write(NVC9B0_SET_IN_BUF_BASE_OFFSET, NVDecPush::address(stream));
    push.write(NVC9B0_SET_PICTURE_INDEX, 8U);
    push.write(NVC9B0_SET_COLOC_DATA_OFFSET, NVDecPush::address(area + l.mvOffset[plan.slot]));
    push.write(NVC9B0_SET_NVDEC_STATUS_OFFSET, NVDecPush::address(upload + offsetof(NVVideoAv1Upload, status)));
    if (plan.applyGrain) {
        const uint64_t dispBase = area + static_cast<uint64_t>(plan.outputSlot) * l.stride;
        push.write(NVC9B0_SET_DISPLAY_BUF_SIZE, static_cast<uint32_t>(l.stride >> 8));
        push.write(NVC9B0_SET_DISPLAY_BUF_LUMA_OFFSET, NVDecPush::address(dispBase));
        push.write(NVC9B0_SET_DISPLAY_BUF_CHROMA_OFFSET, NVDecPush::address(dispBase + l.lumaBytes));
    }

    push.method(NVC9B0_SET_PICTURE_LUMA_OFFSET0, 34);
    for (unsigned plane = 0; plane < 2; ++plane) {
        const uint64_t planeOff = plane ? l.lumaBytes : 0ULL;
        for (unsigned i = 0; i < 17; ++i) {
            uint32_t slot = 0U;
            if (i < 7U)
                slot = plan.refSlot[i];
            else if (i == 7U)
                slot = plan.refSlot[0];
            else if (i == 8U)
                slot = plan.slot;
            push.emit(NVDecPush::address(area + static_cast<uint64_t>(slot) * l.stride + planeOff));
        }
    }

    push.write(NVC9B0_SET_INTRA_TOP_BUF_OFFSET, NVDecPush::address(area + l.intraTopOffset));
    push.write(NVC9B0_SET_TILE_SIZE_BUF_OFFSET, NVDecPush::address(upload + offsetof(NVVideoAv1Upload, tileInfo)));
    push.write(NVC9B0_SET_FILTER_BUFFER_OFFSET, NVDecPush::address(area + l.filterOffset));
    if (nvVideoNeedsCfScratch(cls))
        push.write(kNVDecSetScratchOffset, NVDecPush::address(area + l.filterOffset + l.filterBytes));

    const uint64_t probReadVa =
        plan.useDefaultCdf ? (upload + offsetof(NVVideoAv1Upload, probInit)) : (area + l.cdfOffset[plan.probReadSlot]);
    push.write(NVC9B0_AV1_SET_PROB_TAB_READ_BUF_OFFSET, NVDecPush::address(probReadVa));
    push.write(NVC9B0_AV1_SET_PROB_TAB_WRITE_BUF_OFFSET, NVDecPush::address(area + l.cdfOffset[plan.probWriteSlot]));
    push.write(NVC9B0_AV1_SET_SEGMENT_READ_BUF_OFFSET, NVDecPush::address(area + l.segOffset[plan.segReadSlot]));
    push.write(NVC9B0_AV1_SET_SEGMENT_WRITE_BUF_OFFSET, NVDecPush::address(area + l.segOffset[plan.segWriteSlot]));
    push.write(NVC9B0_AV1_SET_COL_MV0_READ_BUF_OFFSET,
               NVDecPush::address(area + l.mvOffset[plan.useTemporalMvs[0] ? plan.mfSlot[0] : plan.slot]));
    push.write(NVC9B0_AV1_SET_COL_MV1_READ_BUF_OFFSET,
               NVDecPush::address(area + l.mvOffset[plan.useTemporalMvs[1] ? plan.mfSlot[1] : plan.slot]));
    push.write(NVC9B0_AV1_SET_COL_MV2_READ_BUF_OFFSET,
               NVDecPush::address(area + l.mvOffset[plan.useTemporalMvs[2] ? plan.mfSlot[2] : plan.slot]));
    push.write(NVC9B0_AV1_SET_COL_MVWRITE_BUF_OFFSET, NVDecPush::address(area + l.mvOffset[plan.slot]));
    push.write(NVC9B0_AV1_SET_GLOBAL_MODEL_BUF_OFFSET,
               NVDecPush::address(upload + offsetof(NVVideoAv1Upload, globalModel)));
    push.write(NVC9B0_AV1_SET_FILM_GRAIN_BUF_OFFSET,
               NVDecPush::address(upload + offsetof(NVVideoAv1Upload, filmGrain)));
    return push.finish(done);
}
