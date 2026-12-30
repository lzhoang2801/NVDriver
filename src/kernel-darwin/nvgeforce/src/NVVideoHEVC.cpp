//
// NVVideoHEVC.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoHEVCDecode.hpp"
#include "NVGeForce/NVDecPush.hpp"

void NVVideoHevcUpload::pack(const NVHEVCPicture &p, const NVHEVCLayout &l, uint32_t cls) {
    memset(this, 0, sizeof(*this));
    memcpy(scaling, p.scaling, sizeof(scaling));
    for (unsigned y = 0, k = 0; y < p.numTileRows; ++y) {
        for (unsigned x = 0; x < p.numTileCols; ++x, ++k) {
            reinterpret_cast<uint16_t *>(tiles)[2 * k] = p.colWidth[x];
            reinterpret_cast<uint16_t *>(tiles)[2 * k + 1] = p.rowHeight[y];
        }
    }
    auto &s = pic;
    s.gptimer_timeout_value = 81000000;
    s.stream_len = p.offsets[p.sliceCount];
    s.tileformat = 1;
    s.gob_height = 0;
    s.sw_start_code_e = 1;
    s.framestride[0] = l.pitch / l.bps;
    s.framestride[1] = s.framestride[0];
    s.reserved1 = l.tallFilter;
    s.colMvBuffersize = static_cast<unsigned>(l.colocSlot >> 8);
    s.HevcSaoBufferOffset = static_cast<unsigned>(l.fltSao >> 8);
    s.HevcBsdCtrlOffset = static_cast<unsigned>(l.fltBsd >> 8);
    s.pic_width_in_luma_samples = p.width;
    s.pic_height_in_luma_samples = p.height;
    s.chroma_format_idc = 1;
    s.bit_depth_luma = p.bitDepth;
    s.bit_depth_chroma = p.bitDepth;
    s.log2_min_luma_coding_block_size = p.log2MinCb;
    s.log2_max_luma_coding_block_size = p.log2MaxCb;
    s.log2_min_transform_block_size = p.log2MinTb;
    s.log2_max_transform_block_size = p.log2MaxTb;
    s.max_transform_hierarchy_depth_inter = p.maxThInter;
    s.max_transform_hierarchy_depth_intra = p.maxThIntra;
    s.scalingListEnable = p.scalingList;
    s.amp_enable_flag = p.amp;
    s.sample_adaptive_offset_enabled_flag = p.sao;
    s.pcm_enabled_flag = p.pcm;
    if (p.pcm) {
        s.pcm_sample_bit_depth_luma = p.pcmBitsLuma;
        s.pcm_sample_bit_depth_chroma = p.pcmBitsChroma;
        s.log2_min_pcm_luma_coding_block_size = p.log2MinPcm;
        s.log2_max_pcm_luma_coding_block_size = p.log2MaxPcm;
        s.pcm_loop_filter_disabled_flag = p.pcmLoopFilterDisabled;
    }
    s.sps_temporal_mvp_enabled_flag = p.temporalMvp;
    s.strong_intra_smoothing_enabled_flag = p.strongIntra;
    s.dependent_slice_segments_enabled_flag = p.dependentSlices;
    s.output_flag_present_flag = p.outputFlagPresent;
    s.num_extra_slice_header_bits = p.numExtraBits;
    s.sign_data_hiding_enabled_flag = p.signDataHiding;
    s.cabac_init_present_flag = p.cabacInitPresent;
    s.num_ref_idx_l0_default_active = p.numRefIdxL0;
    s.num_ref_idx_l1_default_active = p.numRefIdxL1;
    s.init_qp = static_cast<unsigned>(26 + p.initQpMinus26 + 6 * (p.bitDepth - 8)) & 127U;
    s.constrained_intra_pred_flag = p.constrainedIntra;
    s.transform_skip_enabled_flag = p.transformSkip;
    s.cu_qp_delta_enabled_flag = p.cuQpDelta;
    s.diff_cu_qp_delta_depth = p.diffCuQpDeltaDepth;
    s.pps_cb_qp_offset = p.cbQpOffset;
    s.pps_cr_qp_offset = p.crQpOffset;
    s.pps_beta_offset = static_cast<char>(2 * p.betaOffsetDiv2);
    s.pps_tc_offset = static_cast<char>(2 * p.tcOffsetDiv2);
    s.pps_slice_chroma_qp_offsets_present_flag = p.sliceChromaQpOffsets;
    s.weighted_pred_flag = p.weightedPred;
    s.weighted_bipred_flag = p.weightedBipred;
    s.transquant_bypass_enabled_flag = p.transquantBypass;
    s.tiles_enabled_flag = p.tilesEnabled;
    s.entropy_coding_sync_enabled_flag = p.entropySync;
    s.num_tile_columns = p.numTileCols;
    s.num_tile_rows = p.numTileRows;
    s.loop_filter_across_tiles_enabled_flag = p.loopFilterAcrossTiles;
    s.loop_filter_across_slices_enabled_flag = p.loopFilterAcrossSlices;
    s.deblocking_filter_control_present_flag = p.deblockingControl;
    s.deblocking_filter_override_enabled_flag = p.deblockingOverride;
    s.pps_deblocking_filter_disabled_flag = p.deblockingDisabled;
    s.lists_modification_present_flag = p.listsModification;
    s.log2_parallel_merge_level = p.log2ParallelMerge;
    s.slice_segment_header_extension_present_flag = p.sliceHeaderExtension;
    s.num_ref_frames = p.numRefFrames;
    s.longtermflag = 0;
    for (unsigned i = 0; i < 16; ++i) {
        if (!((p.refMask >> i) & 1U))
            continue;
        const int64_t distance = static_cast<int64_t>(p.poc) - p.refPoc[i];
        s.RefDiffPicOrderCnts[i] = static_cast<short>(distance < -128 ? -128 : distance > 127 ? 127 : distance);
        if ((p.longTermMask >> i) & 1U)
            s.longtermflag |= static_cast<unsigned short>(1U << (15 - i));
    }
    for (unsigned i = 0; i < 16; ++i) {
        s.initreflistidxl0[i] = p.initL0[i];
        s.initreflistidxl1[i] = p.initL1[i];
    }
    s.IDR_picture_flag = nvHEVCIdr(p.nalType);
    s.RAP_picture_flag = nvHEVCIrap(p.nalType);
    s.curr_pic_idx = p.slot;
    s.sw_hdr_skip_length = p.swHdrSkip;
    s.separate_colour_plane_flag = 0;
    s.log2_max_pic_order_cnt_lsb_minus4 = p.log2MaxPocLsb - 4U;
    s.num_short_term_ref_pic_sets = p.numStRps;
    s.num_long_term_ref_pics_sps = p.numLtSps;
    s.num_delta_pocs_of_rps_idx = p.numDeltaPocsRps;
    s.long_term_ref_pics_present_flag = p.longTermPresent;
    s.num_bits_short_term_ref_pics_in_slice = p.stRpsBits;
    s.v1.hevc_main10_444_ext.log2MaxTransformSkipSize = 2;
    s.v1.hevc_main10_444_ext.HevcFltAboveOffset = static_cast<unsigned>(l.fltAbove >> 8);
    s.v1.hevc_main10_444_ext.HevcSaoAboveOffset = static_cast<unsigned>(l.fltSaoAbove >> 8);
    s.v3.HevcSliceEdgeOffset = static_cast<unsigned>(l.fltEdge >> 8);
    if (nvVideoNeedsCfScratch(cls)) {
        auto *bytes = reinterpret_cast<uint8_t *>(&pic);
        bytes[0x71] = (bytes[0x71] & 0xf0) | nvVideoPlaneKinds(l.bps);
        bytes[0xba] = nvVideoFormat(l.bps);
        scratchSplit = (((2U * p.width + 126) & 0x3ff80) + 319) >> 8;
        reservedStride = 0xffff;
        if (nvVideoNeedsD1Extension(cls))
            memcpy(extension, &kNVDecD1Extension, sizeof(extension));
    }
}

uint32_t NVVideoHevcUpload::encode(
    const NVHEVCPicture &p, const NVHEVCLayout &l, uint64_t upload, uint64_t dpb, uint32_t cls) {
    const uint64_t stream = upload + sizeof(*this);
    const uint64_t filter = dpb + l.filterOffset;
    const uint64_t done = upload + offsetof(NVVideoHevcUpload, completed);
    NVDecPush push(commands);
    push.write(NVC5B0_SET_APPLICATION_ID, NVC5B0_SET_APPLICATION_ID_ID_HEVC);
    push.write(NVC5B0_SET_CONTROL_PARAMS, NVC5B0_SET_CONTROL_PARAMS_CODEC_TYPE_HEVC | (1U << 4));
    push.write(NVC5B0_SET_DRV_PIC_SETUP_OFFSET, NVDecPush::address(upload));
    push.write(NVC5B0_SET_IN_BUF_BASE_OFFSET, NVDecPush::address(stream));
    push.write(NVC5B0_SET_PICTURE_INDEX, p.slot);
    push.write(NVC5B0_SET_COLOC_DATA_OFFSET, NVDecPush::address(dpb + l.colocOffset));
    push.write(NVC5B0_SET_NVDEC_STATUS_OFFSET, NVDecPush::address(upload + offsetof(NVVideoHevcUpload, status)));
    if (nvVideoNeedsCfScratch(cls))
        push.write(kNVDecSetScratchOffset, NVDecPush::address(dpb + l.intraOffset + l.intraBytes));
    if (nvVideoNeedsIntraTop(cls))
        push.write(NVC7B0_SET_INTRA_TOP_BUF_OFFSET, NVDecPush::address(dpb + l.intraOffset));
    push.write(NVC5B0_HEVC_SET_SCALING_LIST_OFFSET, NVDecPush::address(upload + offsetof(NVVideoHevcUpload, scaling)));
    push.write(NVC5B0_HEVC_SET_TILE_SIZES_OFFSET, NVDecPush::address(upload + offsetof(NVVideoHevcUpload, tiles)));
    push.write(NVC5B0_HEVC_SET_FILTER_BUFFER_OFFSET, NVDecPush::address(filter));
    push.write(NVC5B0_HEVC_SET_SAO_BUFFER_OFFSET, NVDecPush::address(filter + l.fltSao));
    push.write(NVC5B0_HEVC_SET_SLICE_INFO_BUFFER_OFFSET, NVDecPush::address(dpb + l.sliceInfoOffset));
    push.method(NVC5B0_SET_PICTURE_LUMA_OFFSET0, 34);
    for (unsigned plane = 0; plane < 2; ++plane) {
        for (unsigned i = 0; i < 17; ++i) {
            const unsigned slot = i < p.slotCount ? i : 0;
            push.emit(NVDecPush::address(dpb + slot * l.stride + (plane ? l.lumaBytes : 0)));
        }
    }
    return push.finish(done);
}
