#include "nvva_encode.hpp"
#include <NVGeForce/NVVideoEncoder.hpp>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

using namespace nvva::avd;

static constexpr uint64_t systemVA = 0x130000000ULL, videoVA = 0x80000000ULL;

struct Mode {
    uint32_t profile, cabac;
};

static constexpr Mode modes[] = {{66, 0}, {77, 0}, {77, 1}, {100, 1}, {1, 1}, {2, 1}};

static NVEncodePicture picture(Mode mode, uint32_t w, uint32_t h) {
    NVEncodePicture p {};
    p.codec = mode.profile < 3 ? kNVVideoCodecHEVC : kNVVideoCodecH264;
    p.width = w;
    p.height = h;
    p.depth = mode.profile == 2 ? 10 : 8;
    p.profile = mode.profile;
    p.cabac = mode.cabac;
    p.idr = 1;
    p.qp = 26;
    p.reference = kNVEncodeNoRef;
    p.capacity = 128U << 20;
    p.fps = 30;
    p.level = nvTu10xLevel(p);
    return p;
}

static void levels() {
    auto p = picture({77, 1}, 1920, 1080);
    assert(nvEncodeMinimumLevel(p) == 40);
    p.level = 42;
    assert(nvTu10xLevel(p) == 42);
    p.level = 30;
    assert(nvTu10xLevel(p) == 40 && !nvTu10xSupported(p));
    p.bitrate = 24000000;
    assert(nvTu10xLevel(p) == 41);
    p.profile = 100;
    assert(nvTu10xLevel(p) == 40);
    p.fps = 60;
    p.level = nvTu10xLevel(p);
    assert(p.level == 42 && nvEncodeValidate(p, p.codec, 0, nullptr, 0xc4b7));
    p.level = 255;
    assert(!nvTu10xLevel(p));
    assert(picture({66, 0}, 176, 144).level == 11);
    assert(picture({77, 0}, 640, 360).level == 30);
    assert(picture({100, 1}, 3840, 2160).level == 51);
    assert(picture({100, 1}, 4096, 4096).level == 60);
    p = picture({2, 1}, 3840, 2160);
    assert(p.level == 150);
    p.fps = 60;
    assert(nvTu10xLevel(p) == 153);
    p.bitrate = 45000000;
    assert(nvTu10xLevel(p) == 156);
    p.level = 183;
    assert(nvTu10xLevel(p) == 183);
    assert(picture({1, 1}, 4096, 2160).level == 150);
    assert(!picture({1, 1}, 4098, 2160).level && !picture({1, 1}, 4096, 4098).level);
    for (bool h : {false, true}) {
        uint32_t prev = 0;
        for (uint32_t pixels = 0; pixels <= 8192 * 8192; pixels += 61) {
            const uint32_t value = nvTu10xTimer(h, pixels);
            assert(value >= 165888000 && value >= prev);
            prev = value;
        }
        assert(nvTu10xTimer(h, 4096 * 2160) > nvTu10xTimer(h, 3840 * 2160));
    }
}

static void bounds(const NVEncodePicture &p, const NVEncodeLayout &l) {
    const bool h = p.codec == kNVVideoCodecHEVC;
    const uint32_t unit = h ? 32 : 16, bps = p.depth == 10 ? 2 : 1;
    const uint32_t cols = (p.width + unit - 1) / unit, rows = (p.height + unit - 1) / unit;
    assert(l.codedWidth == unit * cols && l.codedHeight == unit * rows && l.blocks == cols * rows);
    assert(l.pitch >= l.codedWidth && l.pitch % 64 == 0 && l.pitch == l.reconPitch);
    const uint64_t pitch = l.pitch * bps;
    assert(l.luma == pitch * ((p.height + 31) / 32 * 32) && l.reconLuma == l.luma);
    assert(l.chroma == pitch * ((p.height / 2 + 31) / 32 * 32));
    assert(l.stride % 4096 == 0 && l.stride >= (h ? l.luma + l.chroma + 65536 : l.luma * 2));
    assert(l.status >= sizeof(NVEncodeSetup) && l.status + l.statusSize <= l.input);
    assert(l.output - l.input >= l.stride && l.stride >= l.luma + l.chroma);
    const auto mb = uint64_t((p.width + 15) / 16) * ((p.height + 15) / 16);
    assert(l.streamAllocation >= mb * 384 * bps + (1U << 20) && l.streamAllocation >= l.streamSize);
    assert(l.recon >= uint64_t(l.output) + l.streamAllocation);
    assert(l.slots == (h ? 5U : 4U) && l.hist >= l.recon + uint64_t(l.slots) * l.stride);
    assert(l.histSize == l.codedWidth * 24 && l.histSize <= l.coloc - l.hist);
    assert(l.me[0] >= l.coloc + (h ? 0 : mb * 64));
    assert(l.me[1] >= l.me[0] + mb * 64 && l.state >= l.me[1] + mb * 64);
    assert(l.rcData >= l.state + 0x100000 && l.bytes >= l.rcData + l.activity + 256 * rows);
    assert(l.activity + 256 * rows <= l.statusSize && l.bytes <= (2U << 30));
    if (h)
        assert(l.pass2 == (2 * rows + 1) * 256 && l.activity == 2 * l.pass2);
    else
        assert(l.activity == ((sizeof(nvenc_rc_pic_stat_s) + rows * sizeof(nvenc_mbrow_stat_s) + 255) & ~255U));
    for (auto off : {l.setup, l.status, l.input, l.output, l.recon, l.hist, l.coloc, l.me[0], l.me[1], l.state,
                     l.rcData, l.bytes})
        assert(!(off & 65535));
}

template <class Setup, class Slice>
static void fields(NVEncodeSetup &s, const NVEncodePicture &p, const NVEncodeLayout &l) {
    const bool h = p.codec == kNVVideoCodecHEVC;
    auto &cfg = s.at<Setup>(0);
    for (const auto *r : {&cfg.input_cfg, &cfg.outputpic_cfg, &cfg.refpic_cfg}) {
        assert(r->frame_width_minus1 + 1U == l.codedWidth && r->frame_height_minus1 + 1U == l.codedHeight);
        assert(r->sfc_pitch == l.pitch && r->sfc_pitch_chroma == l.pitch && r->block_height == 2);
        assert(!r->luma_top_frm_offset && r->chroma_top_frm_offset * 256 == l.luma);
        if (h && r == &cfg.input_cfg)
            assert(!r->luma_bot_offset && !r->chroma_bot_offset);
        else
            assert(r->luma_bot_offset * 512 == l.luma && r->chroma_bot_offset * 256 == l.luma + l.chroma / 2);
    }
    const auto &pc = cfg.pic_control;
    assert(pc.hist_buf_size == l.histSize && pc.bitstream_buf_size == l.streamSize && pc.act_stat_offset == l.activity);
    auto &sl = s.at<Slice>(pc.slice_control_offset);
    assert(cfg.rate_control.QP[p.idr ? 2 : 0] == uint8_t(p.qp) && sl.qp_avr == uint8_t(p.qp));
    assert(cfg.rate_control.minQP[0] == (p.depth == 10 ? 244 : 0));
    if constexpr (std::is_same_v<Setup, nvenc_h265_drv_pic_setup_s>) {
        assert(sl.num_ctus == l.blocks);
        assert((1U << pc.ceil_log2_pic_size_in_ctbs) >= l.blocks);
        assert((1U << pc.ceil_log2_pic_size_in_ctbs) < 2 * l.blocks);
        assert(cfg.sps_data.bit_depth_minus_8 == p.depth - 8);
    } else {
        assert(sl.num_mb == l.blocks && cfg.sps_data.level_idc == p.level && cfg.sps_data.profile_idc == p.profile);
        assert(cfg.pps_data.entropy_coding_mode_flag == p.cabac);
        assert(cfg.pps_data.transform_8x8_mode_flag == (p.profile == 100));
    }
    memset(cfg.rate_control.QP, 0, sizeof(cfg.rate_control.QP));
    sl.qp_avr = 0;
}

static void malformed(NVEncodeSetup &s) {
    for (auto mode : modes) {
        const auto p = picture(mode, 854, 480);
        NVEncodeLayout layout {};
        assert(layout.initTu10x(p));
        const auto reject = [&](NVEncodePicture bad) {
            assert(!nvEncodeValidate(bad, p.codec, 0, nullptr, 0xc4b7));
            assert(!s.pack(bad, layout, 0xc4b7, systemVA, 0, 0, 0, videoVA));
        };
        auto bad = p;
        for (auto width : {142U, 855U, p.profile < 3 ? 8194U : 4098U, UINT32_MAX}) {
            bad.width = width;
            reject(bad);
        }
        bad = p;
        for (auto height : {62U, 479U, p.profile < 3 ? 8194U : 4098U, UINT32_MAX}) {
            bad.height = height;
            reject(bad);
        }
        bad = p;
        bad.bitrate = UINT32_MAX;
        reject(bad);
        bad = p;
        bad.level = p.profile < 3 ? 30 : 10;
        reject(bad);
        bad = p;
        bad.reference = 0;
        reject(bad);
        bad = p;
        bad.fps = 241;
        reject(bad);
        bad = p;
        bad.capacity = 0;
        reject(bad);
        assert(!nvEncodeValidate(p, p.codec, UINT32_MAX, &p, 0xc4b7));
        layout.stride -= 4096;
        assert(!s.pack(p, layout, 0xc4b7, systemVA, 0, 0, 0, videoVA));
    }
    auto p = picture({2, 1}, 854, 480);
    nvenc_h265_pic_stat_s st {};
    st.error_status = 2;
    st.num_slices = 1;
    st.pic_type = 3;
    st.total_bit_count = 64;
    st.bitstream_start_pos = 255;
    st.avgQP = 0xfff4;
    NVEncodeResult r {};
    assert(nvTu10xReport(&st, p, 0, 4096, r) && r.qp == uint32_t(-12));
    st.avgQP = 0xfff3;
    assert(!nvTu10xReport(&st, p, 0, 4096, r));
    st.avgQP = 0xffff;
    p.depth = 8;
    assert(!nvTu10xReport(&st, p, 0, 4096, r));
}

static void allDimensions() {
    unsigned count = 0, largest = 0;
    for (Mode mode : {Mode {100, 1}, Mode {1, 1}, Mode {2, 1}}) {
        const unsigned limit = 4096;
        for (unsigned w = 144; w <= limit; w += 2)
            for (unsigned h = 64; h <= limit; h += 2) {
                const auto p = picture(mode, w, h);
                NVEncodeLayout l {};
                assert(nvEncodeValidate(p, p.codec, 0, nullptr, 0xc4b7));
                assert(l.initTu10x(p));
                bounds(p, l);
                if (l.bytes > largest)
                    largest = l.bytes;
                ++count;
            }
    }
    printf("TU10x checked %u even geometries including both HEVC depths, largest layout %u bytes\n", count, largest);
}

static void tile(const NVEncodePicture &p, const NVEncodeLayout &l) {
    const uint32_t bps = p.depth == 10 ? 2 : 1, pitch = l.pitch * bps;
    for (uint32_t plane = 0; plane < 2; ++plane) {
        const uint32_t rows = p.height >> plane, row = p.width * bps;
        std::vector<uint8_t> src(row * rows, 0x6d), dst(plane ? l.chroma : l.luma, 0xaa);
        nvEncodeTile(dst.data(), pitch, src.data(), row, row, rows, l.codedHeight >> plane,
                     plane ? bps : 0, l.codedWidth * bps);
        for (uint32_t y = 0; y < l.codedHeight >> plane; ++y) {
            for (uint32_t x = 0; x < pitch; ++x) {
                const auto offset = y / 16 * pitch * 16 + x / 64 * 1024 + y % 4 * 16 +
                                    (y & 4) * 32 + (y & 8) * 64 + x % 16 + (x & 16) * 4 + (x & 32) * 8;
                const auto pad = plane && (bps == 1 || x % 2) ? 128 : 0;
                assert(offset < dst.size());
                assert(dst[offset] == (x >= l.codedWidth * bps ? 0xaa : x < row && y < rows ? 0x6d : pad));
            }
        }
    }
}

static void headers(const std::string &dir, Mode m) {
    auto p = picture(m, 854, 478);
    const bool h = p.codec == kNVVideoCodecHEVC;
    p.level = h ? 120 : 41;
    uint8_t header[512];
    const auto len = encodeHeaders(p, false, header, sizeof(header), 0xc4b7);
    assert(len);
    const auto path = dir + "/tu-" + std::to_string(p.profile) + "-" + std::to_string(p.cabac);
    FILE *f = fopen(path.c_str(), "wb");
    assert(f && fwrite(header, 1, len, f) == len);
    const uint8_t avc[] = {0, 0, 0, 1, 0x65, 0xb8, 4, 0xaf, 0x88, 0x80};
    const uint8_t hevc[] = {0, 0, 0, 1, 0x26, 1, 0xac, 0xe0, 0x88, 0x80};
    assert(fwrite(h ? hevc : avc, 1, 10, f) == 10 && !fclose(f));
}

int main(int argc, char **argv) {
    assert(argc == 2);
    levels();
    if (getenv("NV_TU10X_TRACES"))
        allDimensions();
    const unsigned sizes[][2] = {{144, 64}, {146, 66}, {176, 144}, {640, 360}, {854, 480}, {854, 478},
                                 {1366, 768}, {1440, 1080}, {2560, 1440}, {3840, 2160}, {4096, 2160},
                                 {4096, 4096}, {4094, 4094}};
    auto s = std::make_unique<NVEncodeSetup>();
    malformed(*s);
    auto control = std::make_unique<NVEncodeSetup>();
    unsigned cases = 0, packed = 0;
    for (auto mode : modes) {
        headers(argv[1], mode);
        for (const auto &size : sizes) {
            const bool h = mode.profile < 3;
            const auto first = picture(mode, size[0], size[1]);
            NVEncodeLayout l {};
            assert(l.initTu10x(first));
            bounds(first, l);
            if (size[0] == 146 || size[0] == 854 || size[0] == 1366)
                tile(first, l);
            ++cases;
            for (uint32_t frame : {0U, 1U}) {
                auto p = first;
                p.idr = !frame;
                p.reference = frame ? 0 : kNVEncodeNoRef;
                const int minQP = p.depth == 10 ? -12 : 0;
                for (int qp = minQP - 1; qp <= 52; ++qp) {
                    p.qp = static_cast<uint32_t>(qp);
                    const bool valid = qp >= minQP && qp <= 51;
                    assert(nvEncodeValidate(p, p.codec, frame, frame ? &first : nullptr, 0xc4b7) == valid);
                    const unsigned n = s->pack(p, l, 0xc4b7, systemVA, frame, frame, 0, videoVA);
                    assert(bool(n) == valid && n <= 64);
                    if (!valid)
                        continue;
                    ++packed;
                    if (h)
                        fields<nvenc_h265_drv_pic_setup_s, nvenc_h265_slice_control_s>(*s, p, l);
                    else
                        fields<nvenc_h264_drv_pic_setup_s, nvenc_h264_slice_control_s>(*s, p, l);
                    if (qp == minQP)
                        *control = *s;
                    else
                        assert(!memcmp(s->data, control->data, sizeof(s->data)) &&
                               !memcmp(s->commands, control->commands, sizeof(s->commands)));
                }
            }
        }
    }
    printf("TU10x geometry: %u size/profile combinations, %u IDR/P setups, QP isolation and padding passed\n", cases, packed);
}
