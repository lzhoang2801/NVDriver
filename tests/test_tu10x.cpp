#include "nvva_encode.hpp"
#include <NVGeForce/NVVideoEncoder.hpp>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <memory>

using namespace nvva::avd;

static void checkBounds() {
    assert(nvEncodeDimensions(kNVVideoCodecH264, 3840, 2160));
    assert(nvEncodeDimensions(kNVVideoCodecH264, 1920, 1088));
    assert(!nvEncodeDimensions(kNVVideoCodecHEVC, UINT32_MAX, 1080));
    assert(!nvVideoImplementedEncodeMask(NVRM_ARCH_ADA, 0xc4b7));
    assert(!nvVideoImplementedEncodeMask(NVRM_ARCH_AMPERE, 0xc4b7));
    assert(!nvVideoImplementedEncodeMask(NVRM_ARCH_TURING, 0xc9b7));
    assert(nvVideoImplementedEncodeMask(NVRM_ARCH_TURING, 0xc4b7) == 3);
    uint8_t pixels[64] {}, tiled[1024] {};
    nvEncodeTile(tiled, 64, pixels, 64, 64, 1, 16, 2);
    assert(tiled[15] == 0 && tiled[16] == 0 && tiled[17] == 128 && tiled[1023] == 128);
}

static void tile(uint32_t width, uint32_t height, uint32_t bps, uint32_t codec) {
    NVEncodePicture p {};
    assert(nvEncodeDimensions(codec, width, height) && (bps == 1 || bps == 2));
    p.width = width;
    p.height = height;
    p.codec = codec;
    p.profile = codec == kNVVideoCodecHEVC ? bps : 100;
    p.cabac = 1;
    p.idr = 1;
    p.qp = 18;
    p.depth = bps == 1 ? 8 : 10;
    p.fps = 30;
    p.level = nvTu10xLevel(p);
    NVEncodeLayout l {};
    assert(l.initTu10x(p));
    const auto row = width * bps, length = row * height;
    const auto size = l.output - l.input;
    auto src = std::make_unique<uint8_t[]>(length * 3 / 2);
    auto out = std::make_unique<uint8_t[]>(size);
    assert(fread(src.get(), 1, length * 3 / 2, stdin) == length * 3 / 2);
    for (unsigned i = 0; i < 2; ++i)
        nvEncodeTile(out.get() + l.luma * i, l.pitch * bps, src.get() + length * i, row, row, height >> i,
                     l.codedHeight >> i, i ? bps : 0, l.codedWidth * bps);
    assert(fwrite(out.get(), 1, size, stdout) == size);
}

int main(int argc, char **argv) {
    if (argc == 5) {
        tile(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
        return 0;
    }
    checkBounds();
    auto s = std::make_unique<NVEncodeSetup>();
    constexpr uint64_t base = 0x130000000ULL;
    constexpr uint64_t vram = 0x80000000ULL;
    unsigned frame, number, idrID;
    NVEncodePicture p {};
    while (scanf("%u%u%u%u%u%u%u%u", &p.width, &p.height, &p.profile, &p.level, &p.qp, &frame, &number, &idrID) == 8) {
        uint32_t status[32];
        for (auto &word : status)
            assert(scanf("%x", &word) == 1);
        const bool h = p.profile < 3;
        p.codec = h ? kNVVideoCodecHEVC : kNVVideoCodecH264;
        p.depth = p.profile == 2 ? 10 : 8;
        p.cabac = p.profile != 77;
        p.idr = !number;
        p.reference = p.idr ? kNVEncodeNoRef : ((frame - 1) & 1);
        p.capacity = 1U << 24;
        p.fps = 30;
        assert(nvEncodeValidate(p, p.codec, frame, frame ? &p : nullptr, 0xc4b7));
        NVEncodeLayout l {};
        assert(l.initTu10x(p));
        assert(l.status >= sizeof(*s) && l.statusSize <= l.input - l.status);
        assert(l.luma + l.chroma <= l.output - l.input && l.recon == l.output + l.streamAllocation);
        assert(l.streamAllocation >= l.streamSize);
        assert(l.slots == (h ? 5U : 4U) && l.stride * l.slots <= l.hist - l.recon);
        assert(l.histSize <= l.coloc - l.hist && l.bytes >= l.rcData + 65536);
        auto bad = p;
        bad.rate = kNVEncodeVBR;
        assert(!nvTu10xSupported(bad));
        bad.rate = kNVEncodeCBR;
        assert(!nvTu10xSupported(bad));
        bad = p;
        bad.cabac = 2;
        assert(!nvTu10xSupported(bad));
        bad = p;
        bad.profile = 66;
        bad.cabac = 1;
        assert(!nvTu10xSupported(bad));
        bad = p;
        bad.qp = 52;
        assert(!nvTu10xSupported(bad));
        bad = p;
        bad.level = 0;
        assert(!nvTu10xSupported(bad));
        assert(!s->pack(p, l, 0xc9b7, base, frame, number));
        constexpr auto tail = (1ULL << 40) - 65536;
        assert(!s->pack(p, l, 0xc4b7, tail, frame, number, idrID, vram));
        assert(!s->pack(p, l, 0xc4b7, base + 4, frame, number, idrID, vram));
        assert(!s->pack(p, l, 0xc4b7, base, frame, number, idrID, vram + 256));
        assert(!s->pack(p, l, 0xc4b7, base, frame, number, idrID, tail));
        assert(!s->pack(p, l, 0xc4b7, base, frame, number, idrID, base + l.output));
        assert(!s->pack(p, l, 0xc4b7, base, frame, number, idrID, 0));
        const unsigned n = s->pack(p, l, 0xc4b7, base, frame, number, idrID, vram);
        assert(n >= 12 && n <= 64);
        assert(s->commands[n - 1] == 0x1003 && s->commands[n - 3] == frame + 1);
        NVEncodeResult result {};
        assert(nvTu10xReport(status, p, number, l.streamSize, result));
        assert(result.bytes == status[2] / 8 && result.qp == p.qp && result.cost == status[h ? 18 : 13]);
        assert(!nvTu10xReport(status, p, number + 1, l.streamSize, result));
        assert(!nvTu10xReport(status, p, number, status[8] + result.bytes - 1, result));
        bad = p;
        bad.capacity = result.bytes - 1;
        assert(!nvTu10xReport(status, bad, number, l.streamSize, result));
        for (unsigned index : {1U, 2U, 3U, 4U, 8U, 9U}) {
            status[index] ^= 1;
            assert(!nvTu10xReport(status, p, number, l.streamSize, result));
            status[index] ^= 1;
        }
        uint8_t headers[512];
        const uint32_t size = encodeHeaders(p, false, headers, sizeof(headers), 0xc4b7);
        assert(size);
        const uint32_t info[] = {n, size, l.stride, l.statusSize, l.output - l.input, l.streamSize, l.hist - l.recon,
                                 l.setup, l.hist, l.coloc, l.me[0], l.me[1], l.state, l.recon, l.status, l.output,
                                 l.input, l.rcData, offsetof(NVEncodeSetup, completed)};
        fwrite(info, sizeof(info), 1, stdout);
        fwrite(s->data, sizeof(s->data), 1, stdout);
        fwrite(s->commands, 4, n, stdout);
        fwrite(headers, 1, size, stdout);
    }
}
