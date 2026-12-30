//
// NVVideoEncodePicture.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoEncoder.hpp"

template <typename T>
void NVEncodeSetup::common(T &s, const NVEncodePicture &p, const NVEncodeLayout &l, const NVVideoEncodeClass &policy) {
    const bool hevc = p.codec == kNVVideoCodecHEVC;
    s.magic = policy.magic;
    auto &in = s.input_cfg;
    auto &ref = s.refpic_cfg;
    auto &pc = s.pic_control;
    memset(pc.l0, -2, sizeof(pc.l0));
    memset(pc.l1, -2, sizeof(pc.l1));
    pc.hist_buf_size = l.histSize;
    pc.bitstream_buf_size = l.streamSize;
    pc.pic_type = p.idr ? 3 : 0;
    pc.ref_pic_flag = 1;
    if (!p.idr && (hevc || policy.tu10x())) {
        memset(pc.temp_dist_l0, -1, sizeof(pc.temp_dist_l0));
        memset(pc.temp_dist_l1, -1, sizeof(pc.temp_dist_l1));
        memset(pc.dist_scale_factor, -1, sizeof(pc.dist_scale_factor));
    }
    rateControl(s.rate_control, p, policy);
    if (policy.tu10x()) {
        ref.frame_width_minus1 = static_cast<uint16_t>(l.codedWidth - 1);
        ref.frame_height_minus1 = static_cast<uint16_t>(l.codedHeight - 1);
        ref.sfc_pitch = ref.sfc_pitch_chroma = static_cast<uint16_t>(l.pitch);
        ref.luma_bot_offset = l.luma / 512;
        ref.chroma_top_frm_offset = l.luma / 256;
        ref.chroma_bot_offset = ref.chroma_top_frm_offset + l.chroma / 512;
        ref.block_height = 2;
        in = s.outputpic_cfg = ref;
        if (hevc)
            in.luma_bot_offset = in.chroma_bot_offset = 0;
        pc.slice_control_offset = hevc ? 0x5500 : 0x5000;
        pc.me_control_offset = hevc ? 0x400 : 0x3000;
        pc.md_control_offset = hevc ? 0x3400 : 0x3c00;
        pc.q_control_offset = hevc ? 0x5400 : 0x4400;
        pc.wp_control_offset = hevc ? 0x6500 : 0x7000;
        pc.slice_stat_offset = pc.mpec_stat_offset = pc.stats_fifo_offset = 0x100;
        pc.chroma_skip_threshold_4x4 = 8;
    } else {
        in.frame_width_minus1 = static_cast<uint16_t>(p.width - 1);
        in.frame_height_minus1 = static_cast<uint16_t>(p.height - 1);
        in.sfc_pitch = in.sfc_pitch_chroma = static_cast<uint16_t>(l.pitch);
        in.block_height = 2;
        ref = in;
        ref.sfc_pitch = ref.sfc_pitch_chroma = static_cast<uint16_t>(l.reconPitch);
        s.outputpic_cfg = ref;
        if (!p.idr) {
            pc.l0[0] = static_cast<char>(p.reference * 2);
            pc.temp_dist_l0[0] = 1;
        }
        pc.me_control_offset = sizeof(nvenc_h265_drv_pic_setup_s);
        pc.slice_control_offset = 0x700;
        pc.md_control_offset = 0x500;
        pc.q_control_offset = 0x600;
        pc.e4byteStartCode = 1;
        pc.enable_source_image_padding = 1;
    }
}

void NVEncodeSetup::avc(const NVEncodePicture &p,
                        const NVEncodeLayout &l,
                        const NVVideoEncodeClass &policy,
                        uint32_t number,
                        uint32_t idrID) {
    auto &s = at<nvenc_h264_drv_pic_setup_s>(0);
    common(s, p, l, policy);
    const bool tu = policy.tu10x();
    if (policy.blackwellCf()) {
        auto &cf = at<NVEncodeAvcCf>(0);
        cf.timer = l.timer;
        cf.extension = policy.blackwellD1() ? 15 : 0;
        cf.inputKinds = nvVideoPlaneKinds(1);
        cf.referenceKinds = cf.inputKinds * 0x11;
    } else {
        s.gpTimer_timeout_val = l.timer;
    }
    auto &sp = s.sps_data;
    sp.profile_idc = p.profile;
    sp.level_idc = p.level;
    sp.chroma_format_idc = 1;
    sp.pic_order_cnt_type = 2;
    sp.log2_max_frame_num_minus4 = sp.log2_max_pic_order_cnt_lsb_minus4 = 4;
    sp.frame_mbs_only = 1;
    s.pps_data.deblocking_filter_control_present_flag = 1;
    s.pps_data.entropy_coding_mode_flag = p.cabac;
    s.pps_data.num_ref_idx_l0_active_minus1 = tu ? 2 : 0;
    s.pps_data.transform_8x8_mode_flag = p.profile == 100;
    auto &pc = s.pic_control;
    const auto refs = tu ? (number < 3 ? number : 3U) : (p.idr ? 0U : 1U);
    if (tu) {
        avcRateControl(s.rate_control, l.blocks, number);
        for (unsigned i = 0; i < refs; ++i) {
            pc.l0[i] = static_cast<char>(2 * ((number - 1 - i) % 4));
            pc.temp_dist_l0[i] = static_cast<char>(i + 1);
            for (auto &row : pc.dist_scale_factor)
                row[i] = 256;
        }
        if (refs)
            pc.diff_pic_order_cnt_zero[0] = pc.diff_pic_order_cnt_zero[1] = 0x01010101U * (256 - (1U << refs));
        pc.accurate_skip_mv = pc.intra_sel_4x4_enable = 1;
        pc.intra_sel_4x4_threshold = 1500;
        pc.act_stat_offset = l.activity;
    } else {
        if (p.rate)
            s.rate_control.iSizeRatioX = s.rate_control.iSizeRatioY = 1;
        for (auto &row : pc.dist_scale_factor)
            for (auto &v : row)
                v = 256;
        if (!p.idr)
            pc.diff_pic_order_cnt_zero[0] = pc.diff_pic_order_cnt_zero[1] = 0xfcfcfcfc;
    }
    pc.frame_num = number & 255;
    pc.pic_order_cnt_lsb = (number * 2) & 255;
    pc.idr_pic_id = p.idr ? idrID : 0;
    pc.cabac_zero_word_enable = 1;
    auto &sl = at<nvenc_h264_slice_control_s>(pc.slice_control_offset);
    sl.num_mb = l.blocks;
    sl.qp_avr = p.qp;
    sl.qp_slice_max = 51;
    sl.num_ref_idx_active_override_flag = refs == 1 || refs == 2;
    sl.num_ref_idx_l0_active_minus1 = refs ? refs - 1 : 0;
    auto &me = at<nvenc_h264_me_control_s>(pc.me_control_offset);
    setupAvcMotion(&me, !p.idr);
    if (!tu && number == 1)
        me.predsrc.self_temporal_enable = 0;
    setupAvcModes(&at<nvenc_h264_md_control_s>(pc.md_control_offset), !p.idr, p.profile == 100);
    setupAvcQuantization(at<nvenc_h264_quant_control_s>(pc.q_control_offset));
}

void NVEncodeSetup::hevc(const NVEncodePicture &p,
                         const NVEncodeLayout &l,
                         const NVVideoEncodeClass &policy,
                         uint32_t number) {
    auto &s = at<nvenc_h265_drv_pic_setup_s>(0);
    s.gpTimer_timeout_val = l.timer;
    common(s, p, l, policy);
    const bool tu = policy.tu10x();
    if (!tu) {
        const auto pitch = l.reconPitch * (p.depth == 10 ? 2U : 1U);
        auto &ref = s.refpic_cfg;
        ref.frame_width_minus1 = static_cast<uint16_t>(l.codedWidth - 1);
        ref.frame_height_minus1 = static_cast<uint16_t>(l.codedHeight - 1);
        ref.luma_bot_offset = l.codedHeight / 2 * pitch / 256;
        ref.chroma_bot_offset = l.align(l.codedHeight / 2, 32) / 2 * pitch / 256;
        s.outputpic_cfg = ref;
    }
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
    if (policy.blackwellCf()) {
        data[0x184] |= 1U << 6;
        s.reserved[0] = policy.blackwellD1() ? 15 : 0;
    }
    if (policy.blackwellCf() || (!tu && p.depth == 10)) {
        const auto kinds = nvVideoPlaneKinds(p.depth == 10 ? 2 : 1);
        data[0x314] = kinds * 0x11;
        data[0x315] = kinds;
    }
    if (p.rate)
        s.rate_control.i_size_ratio_x = s.rate_control.i_size_ratio_y = 1;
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
    pc.chroma_skip_threshold_4x4 = 8;
    pc.pic_order_cnt_lsb = number & 255;
    if (tu) {
        pc.bitstream_start_pos = 255;
        pc.aq_stat_offset = 256;
        pc.rc_pass2_offset = l.pass2;
        pc.act_stat_offset = l.activity;
    }
    if (!p.idr) {
        if (tu) {
            pc.l0[0] = 0;
            pc.ref_pic_list_modification.NumPocTotalCurr = 1;
            memset(pc.dist_scale_factor[0], 0, sizeof(pc.dist_scale_factor[0]));
        }
        pc.short_term_rps.num_negative_pics = 1;
        pc.short_term_rps.used_by_curr_pic_s0_flag = 1;
        pc.temp_dist_l0[0] = 1;
        pc.poc_entry_l0[0] = 0;
        pc.dist_scale_factor[0][0] = 256;
        pc.same_poc[0] = 1;
        pc.diff_pic_order_cnt_zero[0] = pc.diff_pic_order_cnt_zero[1] = 0xfefefefe;
    }
    auto &sl = at<nvenc_h265_slice_control_s>(pc.slice_control_offset);
    sl.num_ctus = ctus;
    sl.qp_avr = static_cast<uint8_t>(p.qp);
    sl.slice_type = p.idr ? 2 : 0;
    sl.slice_loop_filter_across_slices_enabled_flag = sl.slice_sao_luma_flag = sl.slice_sao_chroma_flag = 1;
    sl.num_ref_idx_active_override_flag = !tu && !p.idr;
    auto &me = at<nvenc_h264_me_control_s>(pc.me_control_offset);
    setupHevcMotion(&me);
    if (!tu && number == 1)
        me.predsrc.self_temporal_enable = 0;
    if (tu) {
        const int limit = l.codedWidth > 1920 || l.codedHeight > 1088 ? 512 : 256;
        me.limit_mv.mv_limit_enable = 1;
        me.limit_mv.left_mvx_int = -4 * limit;
        me.limit_mv.top_mvy_int = -limit;
        me.limit_mv.right_mvx_int = 4 * limit - 1;
        me.limit_mv.bottom_mvy_int = limit - 1;
        me.reserved5 = 4;
        me.reserved[0] = 0x0c;
    }
    setupHevcModes(&at<nvenc_h265_md_control_s>(pc.md_control_offset), policy);
    setupHevcQuantization(&at<nvenc_h265_quant_control_s>(pc.q_control_offset));
}
