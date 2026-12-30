//
// NVVideoEncodeControls.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoEncoder.hpp"

void NVEncodeSetup::setupAvcQuantization(nvenc_h264_quant_control_s &q) {
    static constexpr uint16_t intra[16] {
        1023, 878, 820, 682, 878, 820, 682, 512, 820, 682, 512, 410, 682, 512, 410, 410};
    static constexpr uint16_t inter[16] {
        682, 586, 546, 456, 586, 546, 456, 342, 546, 456, 342, 292, 456, 342, 292, 274};
    q.qpp_run_vector_4x4 = 0x56b;
    q.qpp_run_vector_8x8[0] = 0xaaff;
    q.qpp_run_vector_8x8[1] = 0xffaa;
    q.qpp_run_vector_8x8[2] = 0xf;
    q.qpp_luma8x8_cost = q.qpp_luma16x16_cost = q.qpp_chroma_cost = 15;
    q.dz_4x4_CI = 682;
    q.dz_4x4_CP = 342;
    for (unsigned i = 0; i < 16; ++i) {
        q.dz_4x4_YI[i] = intra[i];
        q.dz_4x4_YP[i] = inter[i];
        q.dz_8x8_YI[i] = q.dz_4x4_CI;
        q.dz_8x8_YP[i] = q.dz_4x4_CP;
    }
}

void NVEncodeSetup::setupAvcMotion(nvenc_h264_me_control_s *me, bool p) {
    me->refinement_mode = 1;
    me->refine_on_search_enable = 1;
    me->fps_mvcost = 1;
    me->sps_mvcost = 1;
    me->sps_cost_func = 1;
    me->partDecisionMadeByFPP = 1;
    nvenc_h264_me_hint_cfg_s *h = &me->predsrc;
    h->self_spatial_search = 1;
    h->self_spatial_enable = 1;
    h->const_mv_search = 1;
    h->const_mv_enable = 1;
    nvenc_h264_me_stamp_s *sh[] {
        &me->shape0, &me->shape1, &me->shape2, &me->shape3, &me->shape4, &me->shape5, &me->shape6};
    if (!p) {
        sh[0]->bitmask[0] = 0x1c1c0000;
        sh[0]->bitmask[1] = 0x1c;
        return;
    }
    h->self_temporal_stamp_l0 = 4;
    h->self_temporal_stamp_l1 = 5;
    h->self_temporal_search = 1;
    h->self_temporal_enable = 1;
    h->coloc_stamp_l0 = 1;
    h->coloc_stamp_l1 = 1;
    h->self_spatial_stamp_l0 = 2;
    h->self_spatial_stamp_l1 = 3;
    h->const_mv_stamp_l1 = 1;
    h->stamp_refidx1_stamp = 6;
    h->stamp_refidx2_stamp = 6;
    h->stamp_refidx3_stamp = 6;
    for (int i = 0; i < 7; i++) {
        sh[i]->bitmask[0] = 0x1e0c0000;
        sh[i]->bitmask[1] = 0x0c;
        sh[i]->hor_adjust = 1;
    }
    me->spatial_hint_pattern = 6;
    me->temporal_hint_pattern = 4;
    me->Cu16partDecisionMadeByFPP = 1;
    me->fbm_op_winner_num_p_frame = 1;
    me->fbm_op_winner_num_b_frame_l0 = 1;
    me->fbm_op_winner_num_b_frame_l1 = 1;
    me->fbm_select_best_cu32_parttype_num = 3;
    me->sps_evaluate_merge_cand_num = 5;
    me->fps_quad_thresh_hold = 50;
    me->external_hint_order = 1;
    me->coloc_hint_order = 1;
    me->hint_type0 = 0;
    me->hint_type1 = 1;
    me->hint_type2 = 2;
    me->hint_type3 = 3;
    me->hint_type4 = 4;
}

void NVEncodeSetup::setupAvcModes(nvenc_h264_md_control_s *md, bool p, bool high) {
    if (high) {
        md->intra_luma8x8_mode_enable = 0x1ff;
        md->priority_ipred_type_ip1 = 3;
    }
    md->intra_luma16x16_mode_enable = 0xf;
    md->intra_chroma_mode_enable = 0xf;
    md->inter_penalty_factor_for_ip1 = 16;
    md->l0_part_16x16_enable = 1;
    md->l0_part_16x8_enable = 1;
    md->l0_part_8x16_enable = 1;
    md->l0_part_8x8_enable = 1;
    md->pskip_enable = 1;
    md->bias_inter_16x8 = -1;
    md->bias_inter_8x16 = -1;
    md->bias_inter_8x8 = -1;
    md->bias_pskip = -1;
    md->bias_bdir = 2;
    md->bias_intra_over_inter = -2;
    md->bias_intra_16x16 = -4;
    md->bias_intra_8x8 = -2;
    md->bias_intra_4x4 = -1;
    md->intra_nxn_bias_multiplier = 32;
    md->intra_most_prob_bias_multiplier = 3;
    md->pskip_bias_multiplier = 2;
    md->pskip_esc_threshold = 9;
    md->bdirect_esc_threshold = 19;
    md->tempmv_wt_spread_threshold = 0xffff;
    md->tempmv_wt_distort_threshold = 0xffff;
    md->mv_cost_enable = 1;
    md->early_intra_mode_type_16x16dc = 1;
    md->early_intra_mode_type_16x16h = 1;
    md->early_intra_mode_type_16x16v = 1;
    md->ip_search_mode = 7;
    md->multiply_bias_with_lambda = 1;
    md->early_termination_ip1 = 1;
    if (!high)
        md->priority_ipred_type_ip1 = 1;
    md->intra_ssd_cnt_4x4 = 1;
    md->intra_ssd_cnt_8x8 = 1;
    md->intra_ssd_cnt_16x16 = 1;
    md->skip_evaluate_enable = 1;
    md->rdo_level = 1;
    md->tu_search_num = 3;
    md->num_1div8_lambda_ssd = 1;
    md->luma_residual_zero_eval = p ? 2 : 0;
}

void NVEncodeSetup::setupHevcMotion(nvenc_h264_me_control_s *me) {
    me->refinement_mode = 1;
    me->refine_on_search_enable = 1;
    me->fps_mvcost = 1;
    me->sps_mvcost = 1;
    me->sps_cost_func = 1;
    nvenc_h264_me_hint_cfg_s *h = &me->predsrc;
    h->self_temporal_stamp_l0 = 1;
    h->self_temporal_stamp_l1 = 1;
    h->self_temporal_search = 1;
    h->self_temporal_enable = 1;
    h->self_spatial_search = 1;
    h->self_spatial_enable = 1;
    h->const_mv_stamp_l0 = 2;
    h->const_mv_stamp_l1 = 2;
    h->const_mv_search = 1;
    h->const_mv_enable = 1;
    h->stamp_refidx1_stamp = 3;
    h->stamp_refidx2_stamp = 3;
    h->stamp_refidx3_stamp = 3;
    nvenc_h264_me_stamp_s *sh[] {
        &me->shape0, &me->shape1, &me->shape2, &me->shape3, &me->shape4, &me->shape5, &me->shape6};
    sh[0]->bitmask[0] = 0xff0c0c00;
    sh[0]->bitmask[1] = 0xc0c;
    sh[0]->hor_adjust = 1;
    sh[1]->bitmask[0] = 0x1e1e0c00;
    sh[1]->bitmask[1] = 0xc;
    sh[1]->hor_adjust = 1;
    sh[1]->ver_adjust = 1;
    sh[2]->bitmask[0] = 0xff0c0c00;
    sh[2]->bitmask[1] = 0xc0c;
    sh[2]->hor_adjust = 1;
    sh[3]->bitmask[0] = 0x1e0c0000;
    sh[3]->bitmask[1] = 0xc;
    sh[3]->hor_adjust = 1;
    me->partDecisionMadeByFPP = 1;
    me->penalty_factor_FPP = 15;
    me->spatial_hint_pattern = 6;
    me->temporal_hint_pattern = 4;
    me->Cu16partDecisionMadeByFPP = 1;
    me->fbm_op_winner_num_p_frame = 1;
    me->fbm_op_winner_num_b_frame_l0 = 1;
    me->fbm_op_winner_num_b_frame_l1 = 1;
    me->fbm_select_best_cu32_parttype_num = 3;
    me->sps_evaluate_merge_cand_num = 3;
    me->fps_quad_thresh_hold = 50;
    me->external_hint_order = 1;
    me->coloc_hint_order = 1;
    me->hint_type0 = 0;
    me->hint_type1 = 1;
    me->hint_type2 = 2;
    me->hint_type3 = 3;
    me->hint_type4 = 4;
}

void NVEncodeSetup::setupHevcModes(nvenc_h265_md_control_s *md, const NVVideoEncodeClass &policy) {
    md->h265_intra_luma4x4_mode_enable = md->h265_intra_luma8x8_mode_enable = 0x55555557;
    md->h265_intra_luma16x16_mode_enable = md->h265_intra_luma32x32_mode_enable = 0x55555557;
    md->h265_intra_luma_mode_enable_leftbits = 0xb6d;
    md->cu16x16_part_2Nx2N_enable = 1;
    md->cu16x16_part_2NxN_enable = 1;
    md->cu16x16_part_Nx2N_enable = 1;
    md->cu16x16_part_NxN_enable = 1;
    md->cu32x32_part_2Nx2N_enable = 1;
    md->cu32x32_part_2NxN_enable = 1;
    md->cu32x32_part_Nx2N_enable = 1;
    md->cu32x32_part_2NxnU_enable = 1;
    md->cu32x32_part_2NxnD_enable = 1;
    md->cu32x32_part_nLx2N_enable = 1;
    md->cu32x32_part_nRx2N_enable = 1;
    md->intra_mode_4x4_enable = 1;
    md->intra_mode_8x8_enable = 1;
    md->intra_mode_16x16_enable = 1;
    md->intra_mode_32x32_enable = 1;
    md->h265_intra_chroma_mode_enable = 0x1f;
    md->tusize_4x4_enable = 1;
    md->tusize_8x8_enable = 1;
    md->tusize_16x16_enable = 1;
    md->tusize_32x32_enable = 1;
    md->pskip_enable = 1;
    md->mv_cost_enable = 1;
    md->ip_search_mode = 7;
    md->tu_search_num_cu16 = 2;
    md->tu_search_num_cu32 = 1;
    md->intra_ssd_cnt_4x4 = 1;
    md->intra_ssd_cnt_8x8 = 1;
    md->intra_ssd_cnt_16x16 = 1;
    md->intra_ssd_cnt_32x32 = 1;
    if (policy.blackwellCf()) {
        auto *bytes = reinterpret_cast<uint8_t *>(md);
        bytes[0x1b] |= 0xc0;
        bytes[0x6c] &= 0xfe;
    }
}
void NVEncodeSetup::setupHevcQuantization(nvenc_h265_quant_control_s *q) {
    q->qpp_run_vector_4x4 = 0x56b;
    q->qpp_run_vector_8x8[0] = 0xaaff;
    q->qpp_run_vector_8x8[1] = 0xffaa;
    q->qpp_run_vector_8x8[2] = 0xf;
    q->qpp_luma8x8_cost = 15;
    q->qpp_luma16x16_cost = 15;
    q->qpp_chroma_cost = 15;
}

void NVEncodeSetup::avcRateControl(nvenc_h264_rc_s &r, uint32_t mb, uint32_t number) {
    r.hrd_type = 0x22;
    r.maxQPD = 6;
    r.baseQPD = 3;
    r.rhopbi[0] = r.rhopbi[1] = r.rhopbi[2] = 256;
    r.framerate = 0x1900;
    r.buffersize = r.nal_cpb_size = r.vcl_cpb_size = 4000000;
    r.vcl_bitrate = 2000000;
    r.nal_bitrate = number == 1 ? 1987200 : number == 2 ? 1993600 : 2000000;
    r.Np = 249;
    r.Bmin = 400000 / mb;
    r.Ravg = r.R = 80000 / mb;
    r.reserve0 = 2;
    r.two_pass_rc = r.iSizeRatioX = r.iSizeRatioY = 1;
}

template <typename T>
void NVEncodeSetup::rateControl(T &r, const NVEncodePicture &p, const NVVideoEncodeClass &policy) {
    if (policy.tu10x()) {
        const bool quality = p.qp == (p.idr ? 16U : 20U);
        r.QP[0] = quality ? 20 : 23;
        r.QP[1] = quality ? 26 : 30;
        r.QP[2] = quality ? 16 : 18;
        r.QP[p.idr ? 2 : 0] = static_cast<uint8_t>(p.qp);
        for (unsigned i = 0; i < 3; ++i) {
            r.minQP[i] = p.depth == 10 ? 244 : 0;
            r.maxQP[i] = 51;
        }
        r.gop_length = 250;
        return;
    }
    for (unsigned i = 0; i < 3; ++i) {
        r.QP[i] = static_cast<uint8_t>(p.qp);
        r.minQP[i] = p.depth == 10 ? 244 : 0;
        r.maxQP[i] = 51;
        r.rhopbi[i] = 256;
    }
    r.gop_length = p.gop ? p.gop : UINT32_MAX;
    r.framerate = static_cast<int>(p.fps);
    if (!p.rate)
        return;
    r.framerate = static_cast<int>(p.fps) << 8;
    r.hrd_type = 2;
    r.maxQPD = 6;
    r.baseQPD = 3;
    r.buffersize = p.vbv;
    r.nal_cpb_size = r.vcl_cpb_size = static_cast<int>(p.vbv);
    r.nal_bitrate = r.vcl_bitrate = static_cast<int>(p.peak);
    const auto denom = uint64_t(p.width) * p.height * p.fps;
    r.R = static_cast<int>(uint64_t(p.peak) * 256 / denom);
    r.Ravg = static_cast<int>(uint64_t(p.bitrate) * 256 / denom);
    r.Np = static_cast<int>((p.gop - 1) * 16);
    if (p.rate == kNVEncodeCBR) {
        r.hrd_type = 34;
        r.rhopbi[0] = 286;
        r.rhopbi[1] = 317;
        r.Np = static_cast<int>(p.gop - 1);
        r.Bmin = static_cast<int>(p.vbv / 81920);
        r.Ravg = 0;
    }
}

template void NVEncodeSetup::rateControl(nvenc_h264_rc_s &, const NVEncodePicture &, const NVVideoEncodeClass &);
template void NVEncodeSetup::rateControl(nvenc_h265_rc_s &, const NVEncodePicture &, const NVVideoEncodeClass &);

void NVEncodeSetup::initializeRate(nvenc_persistent_state_s &s, const NVEncodePicture &p) {
    const int weights[] {16, 6, 38};
    for (int i = 0; i < 3; ++i) {
        s.Wpbi[i] = weights[i];
        for (int j = 0; j < 3; ++j)
            s.Whist[i][j] = weights[i];
    }
    s.np = static_cast<int>((p.gop - 1) * 16);
    s.nal_cpb_fullness = s.vcl_cpb_fullness = static_cast<int>(p.vbv * 8);
}
