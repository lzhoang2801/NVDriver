// Adapted from mickys/nvenc (MIT), see NOTICE-nvenc-MIT.txt.
#pragma once

#include "NVVideoEncode.hpp"
#include <nvidia/classes/clc9b7.h>
#define NV_NVENC_8_2 1
#include <nvidia/video/nvenc_drv.h>
#undef NV_NVENC_8_2

static_assert(sizeof(nvenc_h264_drv_pic_setup_s) <= 1024 && sizeof(nvenc_h265_drv_pic_setup_s) == 1024);
static_assert(sizeof(nvenc_h264_me_control_s) <= 256 &&
              sizeof(nvenc_h264_md_control_s) <= 256 &&
              sizeof(nvenc_h265_md_control_s) <= 256 &&
              sizeof(nvenc_h265_quant_control_s) <= 256);
static_assert(offsetof(nvenc_pic_stat_s, bitstream_start_pos) == 32 &&
              offsetof(nvenc_h265_pic_stat_s, bitstream_start_pos) == 32);

struct NVEncodeSetup {
    alignas(256) uint8_t data[65536];
    uint32_t commands[96];
    uint32_t completed;

    template <typename T> T &at(uint32_t off) { return *reinterpret_cast<T *>(data + off); }

    static void setup_me(nvenc_h264_me_control_s *me, bool p) {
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
        nvenc_h264_me_stamp_s *sh[] = {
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

    static void setup_md(nvenc_h264_md_control_s *md, bool p, bool high) {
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

    static void setup_me_hevc(nvenc_h264_me_control_s *me) {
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
        nvenc_h264_me_stamp_s *sh[] = {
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

    static void setup_md_hevc(nvenc_h265_md_control_s *md) {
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
    }
    static void setup_q_hevc(nvenc_h265_quant_control_s *q) {
        q->qpp_run_vector_4x4 = 0x56b;
        q->qpp_run_vector_8x8[0] = 0xaaff;
        q->qpp_run_vector_8x8[1] = 0xffaa;
        q->qpp_run_vector_8x8[2] = 0xf;
        q->qpp_luma8x8_cost = 15;
        q->qpp_luma16x16_cost = 15;
        q->qpp_chroma_cost = 15;
    }

    static constexpr uint8_t quant[256] = {
        0x6b, 0x05, 0xff, 0xaa, 0xaa, 0xff, 0x0f, 0x00, 0x0f, 0x0f, 0x0f, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x03,
        0x6e, 0x03, 0x34, 0x03, 0xaa, 0x02, 0x6e, 0x03, 0x34, 0x03, 0xaa, 0x02, 0x00, 0x02, 0x34, 0x03, 0xaa, 0x02,
        0x00, 0x02, 0x9a, 0x01, 0xaa, 0x02, 0x00, 0x02, 0x9a, 0x01, 0x9a, 0x01, 0xaa, 0x02, 0x4a, 0x02, 0x22, 0x02,
        0xc8, 0x01, 0x4a, 0x02, 0x22, 0x02, 0xc8, 0x01, 0x56, 0x01, 0x22, 0x02, 0xc8, 0x01, 0x56, 0x01, 0x24, 0x01,
        0xc8, 0x01, 0x56, 0x01, 0x24, 0x01, 0x12, 0x01, 0xaa, 0x02, 0x56, 0x01, 0xaa, 0x02, 0xaa, 0x02, 0xaa, 0x02,
        0xaa, 0x02, 0xaa, 0x02, 0xaa, 0x02, 0xaa, 0x02, 0xaa, 0x02, 0xaa, 0x02, 0xaa, 0x02, 0xaa, 0x02, 0xaa, 0x02,
        0xaa, 0x02, 0xaa, 0x02, 0xaa, 0x02, 0xaa, 0x02, 0x56, 0x01, 0x56, 0x01, 0x56, 0x01, 0x56, 0x01, 0x56, 0x01,
        0x56, 0x01, 0x56, 0x01, 0x56, 0x01, 0x56, 0x01, 0x56, 0x01, 0x56, 0x01, 0x56, 0x01, 0x56, 0x01, 0x56, 0x01,
        0x56, 0x01, 0x56, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00};

    static void initializeRate(nvenc_persistent_state_s &s, const NVEncodePicture &p) {
        const int weights[] = {16, 6, 38};
        for (int i = 0; i < 3; ++i) {
            s.Wpbi[i] = weights[i];
            for (int j = 0; j < 3; ++j)
                s.Whist[i][j] = weights[i];
        }
        s.np = static_cast<int>((p.gop - 1) * 16);
        s.nal_cpb_fullness = s.vcl_cpb_fullness = static_cast<int>(p.vbv * 8);
    }

    template <typename T> static void rateControl(T &r, const NVEncodePicture &p) {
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

    template <typename T> static void common(T &s, const NVEncodePicture &p, const NVEncodeLayout &l, uint32_t magic) {
        s.magic = magic;
        auto &in = s.input_cfg;
        in.frame_width_minus1 = static_cast<uint16_t>(p.width - 1);
        in.frame_height_minus1 = static_cast<uint16_t>(p.height - 1);
        in.sfc_pitch = in.sfc_pitch_chroma = static_cast<uint16_t>(l.pitch);
        in.block_height = 2;
        s.refpic_cfg = in;
        s.refpic_cfg.sfc_pitch = s.refpic_cfg.sfc_pitch_chroma = static_cast<uint16_t>(l.reconPitch);
        s.outputpic_cfg = s.refpic_cfg;
        rateControl(s.rate_control, p);
        auto &pc = s.pic_control;
        memset(pc.l0, -2, sizeof(pc.l0));
        memset(pc.l1, -2, sizeof(pc.l1));
        if (!p.idr) {
            pc.l0[0] = static_cast<char>(p.reference * 2);
            pc.temp_dist_l0[0] = 1;
        }
        pc.slice_control_offset = 0x700;
        pc.me_control_offset = 0x400;
        pc.md_control_offset = 0x500;
        pc.q_control_offset = 0x600;
        pc.hist_buf_size = l.histSize;
        pc.bitstream_buf_size = l.streamSize;
        pc.pic_type = p.idr ? 3 : 0;
        pc.ref_pic_flag = 1;
        pc.e4byteStartCode = 1;
    }

    void avc(const NVEncodePicture &p, const NVEncodeLayout &l, uint32_t magic, uint32_t number) {
        auto &s = at<nvenc_h264_drv_pic_setup_s>(0);
        common(s, p, l, magic);
        s.sps_data.profile_idc = p.profile;
        s.sps_data.level_idc = p.level;
        s.sps_data.chroma_format_idc = 1;
        s.sps_data.pic_order_cnt_type = 2;
        s.sps_data.log2_max_frame_num_minus4 = 4;
        s.sps_data.log2_max_pic_order_cnt_lsb_minus4 = 4;
        s.sps_data.frame_mbs_only = 1;
        s.pps_data.deblocking_filter_control_present_flag = 1;
        s.pps_data.entropy_coding_mode_flag = p.cabac;
        s.pps_data.transform_8x8_mode_flag = p.profile == 100;
        if (p.rate)
            s.rate_control.iSizeRatioX = s.rate_control.iSizeRatioY = 1;
        auto &pc = s.pic_control;
        for (auto &row : pc.dist_scale_factor)
            for (auto &v : row)
                v = 256;
        if (!p.idr)
            pc.diff_pic_order_cnt_zero[0] = pc.diff_pic_order_cnt_zero[1] = 0xfcfcfcfc;
        pc.frame_num = number & 255;
        pc.pic_order_cnt_lsb = (number * 2) & 255;
        pc.cabac_zero_word_enable = 1;
        auto &sl = at<nvenc_h264_slice_control_s>(0x700);
        sl.num_mb = ((p.width + 15) / 16) * ((p.height + 15) / 16);
        sl.qp_avr = p.qp;
        sl.qp_slice_max = 51;
        sl.num_ref_idx_active_override_flag = !p.idr;
        setup_me(&at<nvenc_h264_me_control_s>(0x400), !p.idr);
        setup_md(&at<nvenc_h264_md_control_s>(0x500), !p.idr, p.profile == 100);
        memcpy(data + 0x600, quant, sizeof(quant));
    }

    void hevc(const NVEncodePicture &p, const NVEncodeLayout &l, uint32_t magic, uint32_t number) {
        auto &s = at<nvenc_h265_drv_pic_setup_s>(0);
        common(s, p, l, magic);
        const auto cw = l.align(p.width, 32), ch = l.align(p.height, 32),
                   pitch = l.reconPitch * (p.depth == 10 ? 2U : 1U);
        auto &rc = s.refpic_cfg;
        rc.frame_width_minus1 = static_cast<uint16_t>(cw - 1);
        rc.frame_height_minus1 = static_cast<uint16_t>(ch - 1);
        rc.luma_bot_offset = ch / 2 * pitch / 256;
        rc.chroma_bot_offset = l.align(ch / 2, 32) / 2 * pitch / 256;
        s.outputpic_cfg = rc;
        auto &sp = s.sps_data;
        sp.chroma_format_idc = 1;
        sp.log2_max_pic_order_cnt_lsb_minus4 = 4;
        sp.min_cu_size = 1;
        sp.max_cu_size = 2;
        sp.max_tu_size = 3;
        sp.max_transform_depth_inter = sp.max_transform_depth_intra = 3;
        sp.amp_enabled_flag = sp.num_short_term_ref_pic_sets = sp.sample_adaptive_offset_enabled_flag = 1;
        sp.bit_depth_minus_8 = p.depth - 8;
        auto &pp = s.pps_data;
        pp.transform_skip_enabled_flag = p.depth == 8;
        pp.pps_loop_filter_across_slices_enabled_flag = pp.cu_qp_delta_enabled_flag = pp.cabac_init_present_flag = 1;
        if (p.depth == 10) {
            reinterpret_cast<uint8_t *>(&pp)[7] |= 8;
            data[0x314] = 0x22;
            data[0x315] = 2;
        }
        if (p.rate)
            s.rate_control.i_size_ratio_x = s.rate_control.i_size_ratio_y = 1;
        auto &pc = s.pic_control;
        memset(pc.poc_entry_l0, -1, sizeof(pc.poc_entry_l0));
        memset(pc.poc_entry_l1, -1, sizeof(pc.poc_entry_l1));
        pc.pic_output_flag = 1;
        pc.codec = 5;
        const uint32_t ctus = (cw / 32) * (ch / 32);
        uint32_t lg = 0;
        while ((1U << lg) < ctus)
            ++lg;
        pc.ceil_log2_pic_size_in_ctbs = lg;
        pc.sao_luma_mode = pc.sao_chroma_mode = 31;
        pc.nal_unit_type = p.idr ? 19 : 1;
        pc.nuh_temporal_id_plus1 = 1;
        pc.qpfifo = pc.enable_source_image_padding = pc.strips_in_frame = 1;
        pc.chroma_skip_threshold_4x4 = 8;
        pc.pic_order_cnt_lsb = number & 255;
        if (!p.idr) {
            pc.short_term_rps.num_negative_pics = 1;
            pc.short_term_rps.used_by_curr_pic_s0_flag = 1;
            memset(pc.temp_dist_l0, -1, sizeof(pc.temp_dist_l0));
            memset(pc.temp_dist_l1, -1, sizeof(pc.temp_dist_l1));
            memset(pc.dist_scale_factor, -1, sizeof(pc.dist_scale_factor));
            pc.temp_dist_l0[0] = 1;
            pc.poc_entry_l0[0] = 0;
            pc.dist_scale_factor[0][0] = 256;
            pc.same_poc[0] = 1;
            pc.diff_pic_order_cnt_zero[0] = pc.diff_pic_order_cnt_zero[1] = 0xfefefefe;
        }
        auto &sl = at<nvenc_h265_slice_control_s>(0x700);
        sl.num_ctus = ctus;
        sl.qp_avr = p.qp;
        sl.slice_type = p.idr ? 2 : 0;
        sl.slice_loop_filter_across_slices_enabled_flag = sl.slice_sao_luma_flag = sl.slice_sao_chroma_flag = 1;
        sl.num_ref_idx_active_override_flag = !p.idr;
        setup_me_hevc(&at<nvenc_h264_me_control_s>(0x400));
        setup_md_hevc(&at<nvenc_h265_md_control_s>(0x500));
        setup_q_hevc(&at<nvenc_h265_quant_control_s>(0x600));
    }

    template <typename T>
    void commonTu10x(T &s, const NVEncodePicture &p, const NVEncodeLayout &l, uint32_t magic) {
        const bool h = p.codec == kNVVideoCodecHEVC;
        s.magic = magic;
        s.gpTimer_timeout_val = l.timer;
        auto &ref = s.refpic_cfg;
        ref.frame_width_minus1 = static_cast<uint16_t>(l.codedWidth - 1);
        ref.frame_height_minus1 = static_cast<uint16_t>(l.codedHeight - 1);
        ref.sfc_pitch = ref.sfc_pitch_chroma = static_cast<uint16_t>(l.pitch);
        ref.luma_bot_offset = l.luma / 512;
        ref.chroma_top_frm_offset = l.luma / 256;
        ref.chroma_bot_offset = ref.chroma_top_frm_offset + l.chroma / 512;
        ref.block_height = 2;
        s.input_cfg = s.outputpic_cfg = ref;
        if (h)
            s.input_cfg.luma_bot_offset = s.input_cfg.chroma_bot_offset = 0;
        auto &r = s.rate_control;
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
        auto &pc = s.pic_control;
        memset(pc.l0, -2, sizeof(pc.l0));
        memset(pc.l1, -2, sizeof(pc.l1));
        if (!p.idr) {
            memset(pc.temp_dist_l0, -1, sizeof(pc.temp_dist_l0));
            memset(pc.temp_dist_l1, -1, sizeof(pc.temp_dist_l1));
            memset(pc.dist_scale_factor, -1, sizeof(pc.dist_scale_factor));
        }
        pc.slice_control_offset = h ? 0x5500 : 0x5000;
        pc.me_control_offset = h ? 0x400 : 0x3000;
        pc.md_control_offset = h ? 0x3400 : 0x3c00;
        pc.q_control_offset = h ? 0x5400 : 0x4400;
        pc.wp_control_offset = h ? 0x6500 : 0x7000;
        pc.hist_buf_size = l.histSize;
        pc.bitstream_buf_size = l.streamSize;
        pc.slice_stat_offset = pc.mpec_stat_offset = pc.stats_fifo_offset = 0x100;
        pc.pic_type = p.idr ? 3 : 0;
        pc.ref_pic_flag = 1;
        pc.chroma_skip_threshold_4x4 = 8;
    }

    void avcTu10x(const NVEncodePicture &p, const NVEncodeLayout &l, uint32_t magic, uint32_t number, uint32_t idrID) {
        auto &s = at<nvenc_h264_drv_pic_setup_s>(0);
        commonTu10x(s, p, l, magic);
        auto &sp = s.sps_data;
        sp.profile_idc = p.profile;
        sp.level_idc = p.level;
        sp.chroma_format_idc = 1;
        sp.pic_order_cnt_type = 2;
        sp.log2_max_frame_num_minus4 = sp.log2_max_pic_order_cnt_lsb_minus4 = 4;
        sp.frame_mbs_only = 1;
        s.pps_data.deblocking_filter_control_present_flag = 1;
        s.pps_data.entropy_coding_mode_flag = p.cabac;
        s.pps_data.num_ref_idx_l0_active_minus1 = 2;
        s.pps_data.transform_8x8_mode_flag = p.profile == 100;
        const auto mb = l.blocks;
        auto &r = s.rate_control;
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
        auto &pc = s.pic_control;
        const auto refs = number < 3 ? number : 3;
        for (unsigned i = 0; i < refs; ++i) {
            pc.l0[i] = static_cast<char>(2 * ((number - 1 - i) % 4));
            pc.temp_dist_l0[i] = static_cast<char>(i + 1);
            for (auto &row : pc.dist_scale_factor)
                row[i] = 256;
        }
        if (refs)
            pc.diff_pic_order_cnt_zero[0] = pc.diff_pic_order_cnt_zero[1] = 0x01010101U * (256 - (1U << refs));
        pc.frame_num = number & 255;
        pc.pic_order_cnt_lsb = (number * 2) & 255;
        pc.idr_pic_id = p.idr ? (idrID & 1) : 0;
        pc.cabac_zero_word_enable = 1;
        pc.accurate_skip_mv = pc.intra_sel_4x4_enable = 1;
        pc.intra_sel_4x4_threshold = 1500;
        pc.act_stat_offset = l.activity;
        auto &sl = at<nvenc_h264_slice_control_s>(pc.slice_control_offset);
        sl.num_mb = mb;
        sl.qp_avr = p.qp;
        sl.qp_slice_max = 51;
        sl.num_ref_idx_active_override_flag = refs == 1 || refs == 2;
        sl.num_ref_idx_l0_active_minus1 = refs ? refs - 1 : 0;
        setup_me(&at<nvenc_h264_me_control_s>(pc.me_control_offset), !p.idr);
        setup_md(&at<nvenc_h264_md_control_s>(pc.md_control_offset), !p.idr, p.profile == 100);
        memcpy(data + pc.q_control_offset, quant, sizeof(quant));
    }

    void hevcTu10x(const NVEncodePicture &p, const NVEncodeLayout &l, uint32_t magic, uint32_t number) {
        auto &s = at<nvenc_h265_drv_pic_setup_s>(0);
        commonTu10x(s, p, l, magic);
        auto &sp = s.sps_data;
        sp.chroma_format_idc = 1;
        sp.log2_max_pic_order_cnt_lsb_minus4 = 4;
        sp.min_cu_size = 1;
        sp.max_cu_size = 2;
        sp.max_tu_size = 3;
        sp.max_transform_depth_inter = sp.max_transform_depth_intra = 3;
        sp.amp_enabled_flag = sp.num_short_term_ref_pic_sets = sp.sample_adaptive_offset_enabled_flag = 1;
        sp.bit_depth_minus_8 = p.depth - 8;
        auto &pp = s.pps_data;
        pp.transform_skip_enabled_flag = p.depth == 8;
        pp.pps_loop_filter_across_slices_enabled_flag = pp.cu_qp_delta_enabled_flag = pp.cabac_init_present_flag = 1;
        if (p.depth == 10)
            reinterpret_cast<uint8_t *>(&pp)[7] |= 8;
        auto &pc = s.pic_control;
        memset(pc.poc_entry_l0, -1, sizeof(pc.poc_entry_l0));
        memset(pc.poc_entry_l1, -1, sizeof(pc.poc_entry_l1));
        pc.pic_output_flag = 1;
        pc.codec = 5;
        const auto ctus = l.blocks;
        unsigned lg = 0;
        while ((1U << lg) < ctus)
            ++lg;
        pc.ceil_log2_pic_size_in_ctbs = lg;
        pc.sao_luma_mode = pc.sao_chroma_mode = 31;
        pc.nal_unit_type = p.idr ? 19 : 1;
        pc.nuh_temporal_id_plus1 = 1;
        pc.qpfifo = pc.strips_in_frame = 1;
        pc.pic_order_cnt_lsb = number & 255;
        pc.bitstream_start_pos = 255;
        pc.aq_stat_offset = 256;
        pc.rc_pass2_offset = l.pass2;
        pc.act_stat_offset = l.activity;
        if (!p.idr) {
            pc.l0[0] = 0;
            pc.short_term_rps.num_negative_pics = 1;
            pc.short_term_rps.used_by_curr_pic_s0_flag = 1;
            pc.ref_pic_list_modification.NumPocTotalCurr = 1;
            pc.temp_dist_l0[0] = 1;
            pc.poc_entry_l0[0] = 0;
            memset(pc.dist_scale_factor[0], 0, sizeof(pc.dist_scale_factor[0]));
            pc.dist_scale_factor[0][0] = 256;
            pc.same_poc[0] = 1;
            pc.diff_pic_order_cnt_zero[0] = pc.diff_pic_order_cnt_zero[1] = 0xfefefefe;
        }
        auto &sl = at<nvenc_h265_slice_control_s>(pc.slice_control_offset);
        sl.num_ctus = ctus;
        sl.qp_avr = static_cast<uint8_t>(p.qp);
        sl.slice_type = p.idr ? 2 : 0;
        sl.slice_loop_filter_across_slices_enabled_flag = sl.slice_sao_luma_flag = sl.slice_sao_chroma_flag = 1;
        auto &me = at<nvenc_h264_me_control_s>(pc.me_control_offset);
        setup_me_hevc(&me);
        const int limit = l.codedWidth > 1920 || l.codedHeight > 1088 ? 512 : 256;
        me.limit_mv.mv_limit_enable = 1;
        me.limit_mv.left_mvx_int = -4 * limit;
        me.limit_mv.top_mvy_int = -limit;
        me.limit_mv.right_mvx_int = 4 * limit - 1;
        me.limit_mv.bottom_mvy_int = limit - 1;
        me.reserved5 = 4;
        me.reserved[0] = 0x0c;
        setup_md_hevc(&at<nvenc_h265_md_control_s>(pc.md_control_offset));
        setup_q_hevc(&at<nvenc_h265_quant_control_s>(pc.q_control_offset));
    }

    uint32_t pack(const NVEncodePicture &p,
                  const NVEncodeLayout &l,
                  uint32_t cls,
                  uint64_t base,
                  uint32_t frame,
                  uint32_t number,
                  uint32_t idrID = 0,
                  uint64_t vram = 0,
                  NVEncodeHistory history = {}) {
        const auto *entry = nvVideoEncodeClass(cls);
        if (!entry || l.layout != entry->layout || !nvVideoSingleCodec(p.codec) || !(entry->mask & p.codec))
            return 0;
        memset(this, 0, sizeof(*this));
        switch (entry->layout) {
        case NVEncodeLayoutID::Tu10x:
            if (!nvEncodeFields(p, p.codec, frame, cls) || !l.matchesTu10x(p) ||
                !base || !vram || ((base | vram) & 65535) ||
                base >= (1ULL << 40) || vram >= (1ULL << 40) || l.recon >= l.bytes ||
                base + l.recon > (1ULL << 40) || vram + (l.bytes - l.recon) > (1ULL << 40) ||
                (base < vram + (l.bytes - l.recon) && vram < base + l.recon) || p.idr != (number == 0) ||
                number > frame || idrID > 1)
                return 0;
            if (p.codec == kNVVideoCodecHEVC)
                hevcTu10x(p, l, entry->magic, number);
            else
                avcTu10x(p, l, entry->magic, number, idrID);
            break;
        case NVEncodeLayoutID::Ada82:
            if (p.codec == kNVVideoCodecHEVC)
                hevc(p, l, entry->magic, number);
            else
                avc(p, l, entry->magic, number);
            break;
        default:
            return 0;
        }
        if (p.idr || p.codec != kNVVideoCodecHEVC)
            history = {};
        if (p.codec == kNVVideoCodecHEVC && !p.idr) {
            if (history.gap > 126 ||
                history.gap > history.skipped ||
                history.skipped >= (entry->layout == NVEncodeLayoutID::Tu10x ? number : frame))
                return 0;
            auto &pc = at<nvenc_h265_drv_pic_setup_s>(0).pic_control;
            pc.nal_unit_type = p.nonReference ? 0 : 1;
            pc.ref_pic_flag = !p.nonReference;
            pc.short_term_rps.delta_poc_s0_minus1[0] = history.gap;
            pc.temp_dist_l0[0] = history.gap + 1;
        }
        switch (entry->methods) {
        case NVEncodeMethods::C4B7:
            return methodsC4B7(p, l, base, vram, number, frame + 1, number - history.skipped);
        case NVEncodeMethods::C9B7:
            return methodsC9B7(p, l, base, frame, frame - history.skipped);
        }
        return 0;
    }

    uint32_t methodsC4B7(const NVEncodePicture &p,
                         const NVEncodeLayout &l,
                         uint64_t base,
                         uint64_t vram,
                         uint32_t number,
                         uint32_t payload,
                         uint32_t recon) {
        const bool h = p.codec == kNVVideoCodecHEVC;
        uint32_t n = 0;
        auto method = [&](uint32_t m, uint32_t value) {
            if (n + 2 > 96 - 12) {
                n = 96;
                return;
            }
            commands[n++] = (1U << 29) | (1U << 16) | (4U << 13) | (m >> 2);
            commands[n++] = value;
        };
        auto address = [&](uint32_t m, uint32_t offset) {
            const auto va = offset < l.recon ? base + offset : vram + (offset - l.recon);
            method(m, static_cast<uint32_t>(va >> 8));
        };
        method(0x200, h ? 3 : 1);
        method(0x700, h ? 0x1104 : 0x1303);
        method(0x704, number);
        address(0x710, l.setup);
        address(0x720, l.hist);
        if (!h) {
            if (!p.idr)
                address(0x728, l.coloc);
            address(0x72c, l.coloc);
        }
        if (!p.idr) {
            address(0x738, l.me[(recon - 1) & 1]);
            address(0x73c, l.me[recon & 1]);
        }
        address(0x724, l.state);
        const auto rec = l.recon + (recon % l.slots) * l.stride;
        address(0x730, rec);
        address(0x74c, rec);
        address(0x718, l.status);
        address(0x71c, l.output);
        address(0x734, l.input);
        address(0x740, l.input);
        address(0x744, l.input);
        address(0x70c, l.rcData);
        for (unsigned i = 0; i < number && i < (h ? 1U : 3U); ++i) {
            const auto slot = (recon - i - 1) % l.slots;
            const auto index = h ? 0 : slot;
            const auto ref = l.recon + slot * l.stride;
            address(0x400 + index * 4, ref);
            address(0x440 + index * 4, ref);
        }
        method(0x300, 0);
        return finishMethods(n, base, payload);
    }

    uint32_t methodsC9B7(
        const NVEncodePicture &p, const NVEncodeLayout &l, uint64_t base, uint32_t frame, uint32_t recon) {
        const bool h = p.codec == kNVVideoCodecHEVC;
        uint32_t n = 0;
        auto method = [&](uint32_t m, uint32_t value) {
            if (n + 2 > 96 - 12) {
                n = 96;
                return;
            }
            commands[n++] = (1U << 29) | (1U << 16) | (4U << 13) | (m >> 2);
            commands[n++] = value;
        };
        auto address = [&](uint32_t m, uint32_t offset) { method(m, static_cast<uint32_t>((base + offset) >> 8)); };
        const auto rec = l.recon + (recon & 1) * l.stride;
        method(NVC9B7_SET_APPLICATION_ID,
               h ? NVC9B7_SET_APPLICATION_ID_ID_NVENC_H265 : NVC9B7_SET_APPLICATION_ID_ID_NVENC_H264);
        method(NVC9B7_SET_CONTROL_PARAMS, (h ? 4U : 3U) | (1U << 8) | (p.rate << 24));
        method(NVC9B7_SET_PICTURE_INDEX, frame);
        address(NVC9B7_SET_IN_DRV_PIC_SETUP, l.setup);
        address(NVC9B7_SET_IOHISTORY, l.hist);
        if (!h)
            address(NVC9B7_SET_OUT_COLOC_DATA, l.coloc);
        address(NVC9B7_SET_OUT_REF_PIC_LUMA, rec);
        address(NVC9B7_SET_OUT_REF_PIC_CHROMA, rec + l.reconLuma);
        address(NVC9B7_SET_OUT_ENC_STATUS, l.status);
        address(NVC9B7_SET_OUT_BITSTREAM, l.output);
        address(NVC9B7_SET_IN_CUR_PIC, l.input);
        address(NVC9B7_SET_IN_CUR_PIC_CHROMA_U, l.input + l.luma);
        address(NVC9B7_SET_IN_CUR_PIC_CHROMA_V, l.input + l.luma);
        address(NVC9B7_SET_IO_RC_PROCESS, l.state);
        address(NVC9B7_SET_IN_RCDATA, l.rcData);
        if (!p.idr) {
            if (!h)
                address(NVC9B7_SET_IN_COLOC_DATA, l.coloc);
            address(NVC9B7_SET_IN_MEPRED_DATA, l.me[recon & 1]);
            address(NVC9B7_SET_OUT_MEPRED_DATA, l.me[(recon + 1) & 1]);
            const auto index = h ? 0 : p.reference;
            const auto ref = l.recon + (h ? ((recon - 1) & 1) : p.reference) * l.stride;
            address(NVC9B7_SET_IN_REF_PIC0_LUMA + 4 * index, ref);
            address(NVC9B7_SET_IN_REF_PIC0_CHROMA + 4 * index, ref + l.reconLuma);
        }
        method(NVC9B7_EXECUTE, 0);
        return finishMethods(n, base, 1);
    }

    uint32_t finishMethods(uint32_t n, uint64_t base, uint32_t payload) {
        if (n > 96 - 12)
            return 0;
        const uint64_t done = base + offsetof(NVEncodeSetup, completed);
        commands[n++] = (1U << 29) | (3U << 16) | (4U << 13) | (NVC9B7_SEMAPHORE_A >> 2);
        commands[n++] = static_cast<uint32_t>(done >> 32);
        commands[n++] = static_cast<uint32_t>(done);
        commands[n++] = payload;
        commands[n++] = (1U << 29) | (1U << 16) | (4U << 13) | (0x304 >> 2);
        commands[n++] = 0;
        commands[n++] = (1U << 29) | (5U << 16) | (0x5cU >> 2);
        commands[n++] = static_cast<uint32_t>(done);
        commands[n++] = static_cast<uint32_t>(done >> 32);
        commands[n++] = payload;
        commands[n++] = 0;
        commands[n++] = 3U | (1U << 12);
        return n;
    }
};

static_assert(sizeof(NVEncodeSetup) <= 0x20000);
static_assert(offsetof(NVEncodeSetup, commands) == 0x10000);
static_assert(offsetof(nvenc_h264_drv_pic_setup_s, gpTimer_timeout_val) == 0x1fc);
static_assert(offsetof(nvenc_h265_drv_pic_setup_s, gpTimer_timeout_val) == 0x30c);
static_assert(sizeof(nvenc_pic_stat_s) == 128 && sizeof(nvenc_h265_pic_stat_s) == 128);

template <typename T> static inline bool nvEncodeReport(
    const T &s, uint32_t frame, uint32_t bound, uint32_t capacity, NVEncodeResult &result) {
    uint32_t bytes = s.total_bit_count / 8;
    if (s.picture_index != frame ||
        (s.error_status & 1U) ||
        s.ucode_error_status ||
        s.num_slices > 1 ||
        !bytes ||
        (s.total_bit_count & 7) ||
        s.bitstream_start_pos >= bound ||
        bytes > bound - s.bitstream_start_pos ||
        bytes > capacity)
        return false;
    result = {bytes, s.total_intra_cost, s.avgQP};
    return true;
}

template <typename T>
static inline bool nvTu10xStatus(const void *data, const NVEncodePicture &p, uint32_t number,
                                 uint32_t bound, NVEncodeResult &result) {
    const bool hevc = p.codec == kNVVideoCodecHEVC;
    T st {};
    memcpy(&st, data, sizeof(st));
    const bool negativeQP = hevc && p.depth == 10 && st.avgQP >= 0xfff4;
    if (st.error_status != 2 || st.pic_type != (p.idr ? 3 : 0) || st.num_slices != 1 ||
        (st.avgQP > 51 && !negativeQP) ||
        st.bitstream_start_pos != (hevc ? 255U : 0U) ||
        !nvEncodeReport(st, number, bound, p.capacity, result) || result.bytes < (hevc ? 6U : 5U))
        return false;
    if (negativeQP)
        result.qp |= 0xffff0000U;
    return st.last_valid_byte_offset == (hevc ? 0U : result.bytes) &&
           st.type1_bit_count == (hevc ? 0U : st.total_bit_count - 32);
}

static inline bool nvTu10xReport(const void *data, const NVEncodePicture &p, uint32_t number,
                                 uint32_t bound, NVEncodeResult &result) {
    return p.codec == kNVVideoCodecHEVC ? nvTu10xStatus<nvenc_h265_pic_stat_s>(data, p, number, bound, result)
                                       : nvTu10xStatus<nvenc_pic_stat_s>(data, p, number, bound, result);
}
