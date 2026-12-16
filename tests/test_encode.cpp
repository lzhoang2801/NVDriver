#include "nvva_avd.hpp"
#include <NVGeForce/NVVideoEncoder.hpp>
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace nvva::avd;

static NVEncodePicture configuration(unsigned profile) {
    const bool avc = profile >= 66;
    return NVEncodePicture {avc ? kNVVideoCodecH264 : kNVVideoCodecHEVC,
                            1920,
                            1080,
                            profile == 2 ? 10U : 8U,
                            profile,
                            avc ? 42U : 123U,
                            profile == 66 ? 0U : 1U,
                            1,
                            25,
                            kNVEncodeNoRef,
                            65536,
                            0,
                            30,
                            0,
                            0,
                            0,
                            0,
                            0};
}

static void validation() {
    assert(nvVideoImplementedEncodeMask(NVRM_ARCH_TURING, 0xc4b7) == 3);
    assert(nvVideoImplementedEncodeMask(NVRM_ARCH_TURING, 0xc5b7) == 0);
    assert(nvVideoImplementedEncodeMask(NVRM_ARCH_AMPERE, 0xc7b7) == 0);
    assert(nvVideoImplementedEncodeMask(NVRM_ARCH_ADA, 0xc9b7) == 3);
    for (auto cls : {0xceb7, 0xcfb7, 0xd1b7})
        assert(nvVideoImplementedEncodeMask(NVRM_ARCH_BLACKWELL, cls) == 0);
    assert(!nvVideoImplementedEncodeMask(NVRM_ARCH_TURING, 0xb4b7));
    assert(!nvVideoImplementedEncodeMask(NVRM_ARCH_AMPERE, 0xc9b7));
    assert(!nvVideoImplementedEncodeMask(0, 0xc4b7));
    assert(nvVideoEncodeSupported(NVRM_ARCH_ADA, 0xc9b7, kNVVideoCodecH264));
    assert(nvVideoEncodeSupported(NVRM_ARCH_ADA, 0xc9b7, kNVVideoCodecHEVC));
    assert(!nvVideoEncodeSupported(NVRM_ARCH_ADA, 0xc9b7, kNVVideoCodecAV1));
    assert(!nvVideoEncodeSupported(NVRM_ARCH_ADA, 0xc9b7, kNVVideoCodecH264 | kNVVideoCodecHEVC));
    NVVideoDecode req {5, 0, sizeof(NVEncodePicture), 6, 7, 0, 1, 0};
    assert(nvEncodeEnvelope(req, 3, 0, false));
    assert(!nvEncodeEnvelope(req, 2, 0, false));
    assert(!nvEncodeEnvelope(req, 3, 1, false));
    assert(!nvEncodeEnvelope(req, 3, 0, true));
    for (unsigned i = 0; i < 8; i++) {
        auto bad = req;
        uint32_t v = UINT32_MAX;
        memcpy(reinterpret_cast<uint8_t *>(&bad) + 4 * i, &v, 4);
        if (i != 0 && i != 3 && i != 4)
            assert(!nvEncodeEnvelope(bad, 3, 0, false));
    }
    req.chromaResource = req.lumaResource;
    assert(!nvEncodeEnvelope(req, 3, 0, false));
    req.chromaResource = req.lumaResource = 0;
    req.inputBytes = sizeof(NVEncodeResult) + 4096;
    assert(nvEncodeEnvelope(req, 3, 0, true));
    req.inputBytes = UINT32_MAX;
    assert(!nvEncodeEnvelope(req, 3, 0, true));
    for (auto profile : {66, 77, 100, 1, 2}) {
        auto p = configuration(profile);
        assert(nvEncodeValidate(p, p.codec, 0, nullptr));
        for (unsigned i = 0; i < sizeof(p) / 4; ++i) {
            auto bad = p;
            uint32_t v = UINT32_MAX;
            if (i == offsetof(NVEncodePicture, reference) / 4)
                v = 0;
            memcpy(reinterpret_cast<uint8_t *>(&bad) + 4 * i, &v, 4);
            assert(!nvEncodeValidate(bad, p.codec, 0, nullptr));
        }
        auto next = p;
        next.idr = 0;
        next.reference = 0;
        assert(nvEncodeValidate(next, p.codec, 1, &p));
        assert(!nvEncodeValidate(next, p.codec, 0, nullptr));
        assert(!nvEncodeValidate(next, p.codec, 2, &p));
        next.width += 2;
        assert(!nvEncodeValidate(next, p.codec, 1, &p));
        auto bad = p;
        bad.width = profile >= 66 ? 4098 : 8194;
        assert(!nvEncodeValidate(bad, p.codec, 0, nullptr));
        bad = p;
        bad.height = 63;
        assert(!nvEncodeValidate(bad, p.codec, 0, nullptr));
        bad = p;
        bad.width = 641;
        assert(!nvEncodeValidate(bad, p.codec, 0, nullptr));
        bad = p;
        bad.qp = 52;
        assert(!nvEncodeValidate(bad, p.codec, 0, nullptr));
        bad = p;
        bad.capacity = 0;
        assert(!nvEncodeValidate(bad, p.codec, 0, nullptr));
        bad = p;
        bad.depth = p.depth == 8 ? 10 : 8;
        assert(!nvEncodeValidate(bad, p.codec, 0, nullptr));
        if (profile == 66) {
            bad = p;
            bad.cabac = 1;
            assert(!nvEncodeValidate(bad, p.codec, 0, nullptr));
        }
        p.rate = kNVEncodeVBR;
        p.gop = 60;
        p.bitrate = 5000000;
        p.peak = 6000000;
        p.vbv = 6000000;
        assert(nvEncodeValidate(p, p.codec, 0, nullptr));
        p.rate = kNVEncodeCBR;
        assert(!nvEncodeValidate(p, p.codec, 0, nullptr));
        p.peak = p.bitrate;
        assert(nvEncodeValidate(p, p.codec, 0, nullptr));
        p.vbv = 1000;
        assert(!nvEncodeValidate(p, p.codec, 0, nullptr));
        p.vbv = UINT32_MAX;
        assert(!nvEncodeValidate(p, p.codec, 0, nullptr));
    }
    nvenc_pic_stat_s status {};
    NVEncodeResult result {};
    status.total_bit_count = 800;
    status.bitstream_start_pos = 20;
    assert(nvEncodeReport(status, 0, 120, 100, result) && result.bytes == 100);
    assert(!nvEncodeReport(status, 0, 119, 100, result));
    assert(!nvEncodeReport(status, 1, 120, 100, result));
    assert(!nvEncodeReport(status, 0, 120, 99, result));
    status.error_status = 1;
    assert(!nvEncodeReport(status, 0, 120, 100, result));
    status.error_status = 2;
    assert(nvEncodeReport(status, 0, 120, 100, result));
    status.num_slices = 2;
    assert(!nvEncodeReport(status, 0, 120, 100, result));
    status.num_slices = 1;
    status.ucode_error_status = 1;
    assert(!nvEncodeReport(status, 0, 120, 100, result));
    status.ucode_error_status = 0;
    status.total_bit_count = 801;
    assert(!nvEncodeReport(status, 0, 120, 100, result));
    status.total_bit_count = 800;
    status.bitstream_start_pos = UINT32_MAX;
    assert(!nvEncodeReport(status, 0, 120, 100, result));
}

static void packing() {
    const uint64_t base = 0x130000000ULL;
    for (auto profile : {66, 77, 100, 1, 2}) {
        auto p = configuration(profile);
        const bool avc = p.codec == kNVVideoCodecH264;
        NVEncodeLayout l {};
        l.init(p);
        NVEncodeSetup upload {};
        for (auto cls : {0U, 0xb4b7U, 0xc5b7U, 0xc7b7U, 0xceb7U, 0xcfb7U, 0xd1b7U, UINT32_MAX}) {
            assert(!nvVideoEncodeClass(cls));
            assert(!upload.pack(p, l, cls, base, 0, 0));
            assert(upload.commands[0] == 0);
        }
        for (uint32_t frame = 0; frame < 3; ++frame) {
            p.idr = frame == 0;
            p.reference = p.idr ? kNVEncodeNoRef : ((frame - 1) & 1);
            const auto n = upload.pack(p, l, 0xc9b7, base, frame, frame);
            assert(n && n <= 64 && upload.commands[1] == (avc ? 1 : 3) && upload.commands[3] == (avc ? 259 : 260));
            assert(upload.commands[5] == frame && upload.commands[7] == base >> 8);
            assert(upload.commands[n - 1] == 0x1003);
            if (avc) {
                auto &s = upload.at<nvenc_h264_drv_pic_setup_s>(0);
                assert(s.magic == 0xc9b70006 && s.sps_data.profile_idc == p.profile && s.sps_data.level_idc == 42);
                assert(s.pps_data.entropy_coding_mode_flag == p.cabac &&
                       s.pps_data.transform_8x8_mode_flag == (profile == 100));
                assert(s.pic_control.frame_num == frame && s.pic_control.pic_type == (frame ? 0 : 3));
                if (frame)
                    assert(s.pic_control.l0[0] == int(p.reference * 2));
                assert(upload.at<nvenc_h264_slice_control_s>(0x700).num_mb == 120 * 68);
            } else {
                auto &s = upload.at<nvenc_h265_drv_pic_setup_s>(0);
                assert(s.magic == 0xc9b70006 && s.sps_data.bit_depth_minus_8 == p.depth - 8);
                assert(s.refpic_cfg.frame_height_minus1 == 1087 && s.pic_control.nal_unit_type == (frame ? 1 : 19));
                assert(upload.at<nvenc_h265_slice_control_s>(0x700).num_ctus == 60 * 34);
                if (frame)
                    assert(s.pic_control.short_term_rps.used_by_curr_pic_s0_flag == 1);
                if (profile == 2)
                    assert(upload.data[0x314] == 0x22 && upload.data[0x315] == 2);
            }
            if (frame) {
                const auto ref = static_cast<uint32_t>((base + l.recon + p.reference * l.stride) >> 8);
                assert(upload.commands[n - 17] == ref);
                assert(upload.commands[n - 15] == ref + l.reconLuma / 256);
            }
        }
        p.rate = kNVEncodeCBR;
        p.gop = 60;
        p.bitrate = p.peak = p.vbv = 5000000;
        upload.pack(p, l, 0xc9b7, base, 2, 2);
        assert(upload.commands[3] >> 24 == 2);
        if (avc)
            assert(upload.at<nvenc_h264_drv_pic_setup_s>(0).rate_control.hrd_type == 34);
        else
            assert(upload.at<nvenc_h265_drv_pic_setup_s>(0).rate_control.Np == 59);
        p.rate = kNVEncodeVBR;
        p.peak = 6000000;
        upload.pack(p, l, 0xc9b7, base, 2, 2);
        if (avc)
            assert(upload.at<nvenc_h264_drv_pic_setup_s>(0).rate_control.Ravg == 20);
        else
            assert(upload.at<nvenc_h265_drv_pic_setup_s>(0).rate_control.R == 24);
        p.width = p.height = 4096;
        l.init(p);
        assert(l.bytes < 1U << 30 && l.output + l.streamSize == l.recon && l.recon + 2 * l.stride == l.hist);
        assert(l.input + l.luma + l.luma / 2 <= l.output);
    }
    uint8_t src[69 * 17], tiled[128 * 32] {};
    for (size_t i = 0; i < sizeof(src); ++i)
        src[i] = static_cast<uint8_t>(i);
    nvEncodeTile(tiled, 128, src, 69, 66, 17);
    assert(tiled[64] == src[16] && tiled[1025] == src[65] && tiled[2048] == src[16 * 69]);
    assert(tiled[16 + 128 + 256 + 512] == src[13 * 69 + 32]);
}

static void hevcReferences() {
    for (auto cls : {0xc4b7U, 0xc9b7U}) {
        for (auto profile : {1, 2}) {
            auto p = configuration(profile);
            NVEncodeLayout layout {};
            const bool tu = cls == 0xc4b7;
            if (tu) {
                p.level = nvTu10xLevel(p);
                assert(layout.initTu10x(p));
            } else
                layout.init(p);
            NVEncodeHistory history {};
            NVEncodeSetup upload {};
            uint32_t last = 0;
            for (uint32_t frame = 0; frame < 270; ++frame) {
                p.idr = frame == 0 || frame == 263;
                p.reference = p.idr ? kNVEncodeNoRef : (frame - 1) & 1;
                p.nonReference = !p.idr && frame % 2;
                const auto number = frame < 263 ? frame : frame - 263;
                if (frame == 1)
                    assert(!upload.pack(p, layout, cls, 0x130000000ULL, frame, number, 0, 0x180000000ULL, {1, 1}));
                const auto n = upload.pack(p, layout, cls, 0x130000000ULL, frame, number, 0, 0x180000000ULL, history);
                assert(n);
                auto &pc = upload.at<nvenc_h265_drv_pic_setup_s>(0).pic_control;
                assert(pc.nal_unit_type == (p.idr ? 19 : p.nonReference ? 0 : 1));
                assert(pc.pic_order_cnt_lsb == (number & 255));
                auto addr = [&](uint32_t method) {
                    for (unsigned j = 0; j + 1 < n; j += 2)
                        if ((upload.commands[j] & 0x1fff) == method / 4)
                            return upload.commands[j + 1];
                    assert(false);
                    return 0U;
                };
                const auto out = addr(tu ? 0x730 : NVC9B7_SET_OUT_REF_PIC_LUMA);
                if (!p.idr) {
                    assert(pc.ref_pic_flag == !p.nonReference);
                    assert(pc.short_term_rps.delta_poc_s0_minus1[0] == int(history.gap));
                    assert(pc.temp_dist_l0[0] == int(history.gap + 1));
                    assert(addr(tu ? 0x400 : NVC9B7_SET_IN_REF_PIC0_LUMA) == last && out != last);
                }
                if (!p.nonReference)
                    last = out;
                history.advance(p);
            }
        }
    }
}

static void catalog() {
    Catalog before(11, nvVideoImplementedEncodeMask(NVRM_ARCH_TURING, 0xc5b7));
    Catalog after(11, nvVideoImplementedEncodeMask(NVRM_ARCH_ADA, 0xc9b7));
    assert(before.caps.functions.count == 4 && after.caps.functions.count == 6);
    for (unsigned i = 0; i < 4; ++i) {
        assert(before.roots[i]->function.selector == after.roots[i]->function.selector);
        assert(before.roots[i]->function.kind == after.roots[i]->function.kind);
        assert(!encodeCodec(after.roots[i]->function));
    }
    assert(encodeCodec(after.encodeAvc.function) == 1 && encodeCodec(after.encodeHevc.function) == 2);
    assert(!encodeCodec({0x20, 0, 0}) && !encodeCodec({0x20, 0x800, 1}));
    assert(matches(after.encodeAvc.inputs[0], nv12) && matches(after.encodeAvc.outputs[0], raw));
    assert(matches(after.encodeHevc.inputs[1], x420));
    uint32_t sps[10] {}, pps[4] {}, nal[4] {}, ctrl[5] {}, stats[90] {}, slice[6] {};
    const uint32_t *slices[] = {slice};
    sps[1] = 100;
    sps[9] = 42;
    pps[3] = 1;
    nal[3] = 5;
    ctrl[4] = 28;
    AvcEncodePayload a {};
    a.pool = 22;
    a.capacity = 16;
    a.read = a.write = 13;
    a.sps = sps;
    a.pps = pps;
    a.nal = nal;
    a.slices = 1;
    a.slice = slices;
    a.controls = ctrl;
    a.stats = stats;
    a.surface = reinterpret_cast<IOSurfaceRef>(uintptr_t(1));
    EncodeFrame f {};
    Command c {after.encodeAvc.function, nullptr, &a, nullptr, nullptr};
    assert(f.parse(c, 1920, 1088, 8, 16) && f.pic.qp == 28 && f.pic.idr && f.pic.profile == 100);
    uint8_t buf[16] {}, bytes[] = {1, 2, 3, 4};
    assert(f.publish(buf, bytes, 2, bytes, {4, 600, 28}));
    assert(a.write == 3 && stats[27] == 48 && stats[15] == 600 && buf[13] == 1 && buf[0] == 2 && buf[2] == 4);
    assert(!f.publish(buf, bytes, 2, bytes, {14, 0, 0}));
    a.read = 16;
    assert(!f.parse(c, 1920, 1088, 8, 16));
    HevcEncodePayload h {};
    h.surface = a.surface;
    h.slices = 1;
    h.slice = slice;
    slice[5] = 2;
    h.nal = 19;
    h.controls = ctrl;
    h.stats = stats;
    c.function = after.encodeHevc.function;
    c.payload = &h;
    EncodeFrame g {};
    assert(g.parse(c, 1920, 1080, 10, 16) && g.pic.idr && g.pic.profile == 2);
    assert(g.publish(buf, nullptr, 0, bytes, {4, 500, 25}) && h.write == 4);
    slice[5] = 0;
    assert(!g.parse(c, 1920, 1080, 10, 16));
}

static void headers(const char *dir) {
    for (auto profile : {66, 77, 100, 1, 2}) {
        auto p = configuration(profile);
        uint8_t data[512] {};
        assert(!encodeHeaders(p, false, data, 8) && !data[8]);
        const uint32_t size = encodeHeaders(p, false, data, sizeof(data));
        assert(size > 16 && size < sizeof(data));
        auto path = std::string(dir) + "/profile" + std::to_string(profile) + (profile >= 66 ? ".h264" : ".hevc");
        FILE *file = fopen(path.c_str(), "wb");
        assert(file && fwrite(data, 1, size, file) == size);
        const uint8_t avc[] = {0, 0, 0, 1, 0x65, 0xb8, 4, 0xaf, 0x88, 0x80};
        const uint8_t hevc[] = {0, 0, 0, 1, 0x26, 1, 0xac, 0xe0, 0x88, 0x80};
        assert(fwrite(profile >= 66 ? avc : hevc, 1, 10, file) == 10);
        assert(!fclose(file));
    }
}

int main(int argc, char **argv) {
    assert(argc == 2);
    validation();
    packing();
    hevcReferences();
    catalog();
    headers(argv[1]);
}
