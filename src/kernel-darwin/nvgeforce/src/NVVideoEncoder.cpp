//
// NVVideoEncoder.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoEncoder.hpp"

uint32_t NVEncodeSetup::pack(const NVEncodePicture &p,
                             const NVEncodeLayout &l,
                             uint32_t cls,
                             uint64_t base,
                             uint32_t frame,
                             uint32_t number,
                             uint32_t idrID,
                             uint64_t vram,
                             NVEncodeHistory history,
                             uint64_t tiled) {
    constexpr uint64_t kNVVideoVaLimit = 1ULL << 40;
    const auto *entry = nvVideoEncodeClass(cls);
    if (!entry || l.layout != entry->layout || !nvVideoSingleCodec(p.codec) || !(entry->mask & p.codec))
        return 0;
    if (!nvEncodeFields(p, p.codec, frame, cls) ||
        (entry->tu10x() && !l.matchesTu10x(p)) ||
        !base ||
        !vram ||
        ((base | vram) & 65535) ||
        base >= kNVVideoVaLimit ||
        vram >= kNVVideoVaLimit ||
        l.input >= l.output ||
        l.output >= l.recon ||
        l.recon >= l.bytes ||
        (tiled && ((tiled & 65535) || tiled >= kNVVideoVaLimit || tiled + (l.output - l.input) > kNVVideoVaLimit)) ||
        base + l.recon > kNVVideoVaLimit ||
        vram + (l.bytes - l.recon) > kNVVideoVaLimit ||
        (base < vram + (l.bytes - l.recon) && vram < base + l.recon) ||
        p.idr != (number == 0) ||
        number > frame ||
        idrID > 1)
        return 0;
    memset(this, 0, sizeof(*this));
    if (p.codec == kNVVideoCodecHEVC)
        hevc(p, l, *entry, number);
    else
        avc(p, l, *entry, number, idrID);
    if (p.idr || p.codec != kNVVideoCodecHEVC)
        history = NVEncodeHistory {};
    if (p.codec == kNVVideoCodecHEVC && !p.idr) {
        if (history.gap > 126 || history.gap > history.skipped || history.skipped >= (entry->tu10x() ? number : frame))
            return 0;
        auto &pc = at<nvenc_h265_drv_pic_setup_s>(0).pic_control;
        pc.nal_unit_type = p.nonReference ? 0 : 1;
        pc.ref_pic_flag = !p.nonReference;
        pc.short_term_rps.delta_poc_s0_minus1[0] = history.gap;
        pc.temp_dist_l0[0] = history.gap + 1;
    }
    const uint64_t input = tiled ? tiled : base + l.input;
    return entry->tu10x()
               ? methodsC4B7(p, l, base, vram, input, number, entry->payload(frame), number - history.skipped)
               : methodsC9B7(p, l, base, vram, input, frame, frame - history.skipped);
}

void NVEncodeSetup::method(uint32_t &n, uint32_t reg, uint32_t value) {
    if (n + 2 > 96 - 12) {
        n = 96;
        return;
    }
    commands[n++] = (1U << 29) | (1U << 16) | (4U << 13) | (reg >> 2);
    commands[n++] = value;
}

void NVEncodeSetup::inputMethods(uint32_t &n, uint64_t input, uint32_t chromaOffset) {
    const auto chroma = static_cast<uint32_t>((input + chromaOffset) >> 8);
    method(n, NVC9B7_SET_IN_CUR_PIC, static_cast<uint32_t>(input >> 8));
    method(n, NVC9B7_SET_IN_CUR_PIC_CHROMA_U, chroma);
    method(n, NVC9B7_SET_IN_CUR_PIC_CHROMA_V, chroma);
}

uint32_t NVEncodeSetup::methodsC4B7(const NVEncodePicture &p,
                                    const NVEncodeLayout &l,
                                    uint64_t base,
                                    uint64_t vram,
                                    uint64_t input,
                                    uint32_t number,
                                    uint32_t payload,
                                    uint32_t recon) {
    const bool h = p.codec == kNVVideoCodecHEVC;
    uint32_t n = 0;
    auto address = [&](uint32_t m, uint32_t offset) {
        const auto va = offset < l.recon ? base + offset : vram + (offset - l.recon);
        method(n, m, static_cast<uint32_t>(va >> 8));
    };
    method(n,
           NVC9B7_SET_APPLICATION_ID,
           h ? NVC9B7_SET_APPLICATION_ID_ID_NVENC_H265 : NVC9B7_SET_APPLICATION_ID_ID_NVENC_H264);
    method(n, NVC9B7_SET_CONTROL_PARAMS, h ? 0x1104 : 0x1303);
    method(n, NVC9B7_SET_PICTURE_INDEX, number);
    address(NVC9B7_SET_IN_DRV_PIC_SETUP, l.setup);
    address(NVC9B7_SET_IOHISTORY, l.hist);
    if (!h) {
        if (!p.idr)
            address(NVC9B7_SET_IN_COLOC_DATA, l.coloc);
        address(NVC9B7_SET_OUT_COLOC_DATA, l.coloc);
    }
    if (!p.idr) {
        address(NVC9B7_SET_IN_MEPRED_DATA, l.me[(recon - 1) & 1]);
        address(NVC9B7_SET_OUT_MEPRED_DATA, l.me[recon & 1]);
    }
    address(NVC9B7_SET_IO_RC_PROCESS, l.state);
    const auto rec = l.recon + (recon % l.slots) * l.stride;
    address(NVC9B7_SET_OUT_REF_PIC_LUMA, rec);
    address(NVC9B7_SET_OUT_REF_PIC_CHROMA, rec);
    address(NVC9B7_SET_OUT_ENC_STATUS, l.status);
    address(NVC9B7_SET_OUT_BITSTREAM, l.output);
    inputMethods(n, input, 0);
    address(NVC9B7_SET_IN_RCDATA, l.rcData);
    for (unsigned i = 0; i < recon && i < (h ? 1U : 3U); ++i) {
        const auto slot = (recon - i - 1) % l.slots;
        const auto index = h ? 0 : slot;
        const auto ref = l.recon + slot * l.stride;
        address(NVC9B7_SET_IN_REF_PIC0_LUMA + index * 4, ref);
        address(NVC9B7_SET_IN_REF_PIC0_CHROMA + index * 4, ref);
    }
    method(n, NVC9B7_EXECUTE, 0);
    return finishMethods(n, base, payload);
}

uint32_t NVEncodeSetup::methodsC9B7(const NVEncodePicture &p,
                                    const NVEncodeLayout &l,
                                    uint64_t base,
                                    uint64_t vram,
                                    uint64_t input,
                                    uint32_t frame,
                                    uint32_t recon) {
    const bool h = p.codec == kNVVideoCodecHEVC;
    uint32_t n = 0;
    auto address = [&](uint32_t m, uint32_t offset) {
        const uint64_t va = offset < l.recon ? base + offset : vram + offset - l.recon;
        method(n, m, static_cast<uint32_t>(va >> 8));
    };
    const auto rec = l.recon + (recon & 1) * l.stride;
    method(n,
           NVC9B7_SET_APPLICATION_ID,
           h ? NVC9B7_SET_APPLICATION_ID_ID_NVENC_H265 : NVC9B7_SET_APPLICATION_ID_ID_NVENC_H264);
    method(n, NVC9B7_SET_CONTROL_PARAMS, (h ? 4U : 3U) | (1U << 8) | (1U << 12) | (p.rate << 24));
    method(n, NVC9B7_SET_PICTURE_INDEX, frame);
    address(NVC9B7_SET_IN_DRV_PIC_SETUP, l.setup);
    address(NVC9B7_SET_IOHISTORY, l.hist);
    if (!h)
        address(NVC9B7_SET_OUT_COLOC_DATA, l.coloc);
    address(NVC9B7_SET_OUT_REF_PIC_LUMA, rec);
    address(NVC9B7_SET_OUT_REF_PIC_CHROMA, rec + l.reconLuma);
    address(NVC9B7_SET_OUT_ENC_STATUS, l.status);
    address(NVC9B7_SET_OUT_BITSTREAM, l.output);
    inputMethods(n, input, l.luma);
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
    method(n, NVC9B7_EXECUTE, 0);
    return finishMethods(n, base, 1);
}

uint32_t NVEncodeSetup::finishMethods(uint32_t n, uint64_t base, uint32_t payload) {
    if (n > 96 - 12)
        return 0;
    const uint64_t done = base + offsetof(NVEncodeSetup, completed);
    commands[n++] = (1U << 29) | (3U << 16) | (4U << 13) | (NVC9B7_SEMAPHORE_A >> 2);
    commands[n++] = static_cast<uint32_t>(done >> 32);
    commands[n++] = static_cast<uint32_t>(done);
    commands[n++] = payload;
    commands[n++] = (1U << 29) | (1U << 16) | (4U << 13) | (NVC9B7_SEMAPHORE_D >> 2);
    commands[n++] = 0;
    commands[n++] = (1U << 29) | (5U << 16) | (0x5cU >> 2);
    commands[n++] = static_cast<uint32_t>(done);
    commands[n++] = static_cast<uint32_t>(done >> 32);
    commands[n++] = payload;
    commands[n++] = 0;
    commands[n++] = 1U << 12;
    return n;
}
