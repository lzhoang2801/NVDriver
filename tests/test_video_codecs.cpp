#include <assert.h>
#include <stdint.h>
#include <string.h>

#include <NVGeForce/NVVideoCodecs.hpp>
#include <NVGeForce/NVVideoH264.hpp>
#include "nvva_h264.hpp"

static void testMatrix() {
    assert(nvVideoImplementedDecodeMask(NVRM_ARCH_TURING, 1) == (kNVVideoCodecH264 | kNVVideoCodecHEVC | kNVVideoCodecVP9));
    assert(nvVideoImplementedDecodeMask(NVRM_ARCH_AMPERE, 1) == (kNVVideoCodecH264 | kNVVideoCodecHEVC | kNVVideoCodecVP9));
    assert(nvVideoImplementedEncodeMask(NVRM_ARCH_TURING, 1) == 0);
    assert(!nvVideoDecodeSupported(NVRM_ARCH_TURING, 0, kNVVideoCodecH264));
}

static void testH264Layout() {
    NVH264Picture picture {};
    picture.widthMB = 120;
    picture.heightMB = 68;
    picture.width = 1920;
    picture.height = 1080;
    picture.maxRefs = 4;
    picture.slot = 0;
    NVH264Layout layout {};
    assert(layout.derive(picture));
    assert(layout.pitch == 1920);
    assert(layout.luma != 0 && layout.bytes != 0);
    picture.maxRefs = 0;
    assert(!layout.derive(picture));
}

static void testH264Recovery() {
    uint32_t sps[1024] {}, pps[512] {};
    sps[1] = 100;
    sps[9] = 40;
    sps[11] = 1;
    sps[0x400 / 4 + 3] = 1;
    auto *g = sps + 0x820 / 4;
    g[0] = 3;
    g[2] = 119;
    g[3] = 67;
    g[4] = g[6] = 1;
    NVVAH264 parser;
    assert(parser.configureAVD(sps, pps));
    NVH264Picture p {};
    uint8_t stream[64] {};
    uint8_t recovery = 0;
    auto decode = [&](const auto &data, int32_t top) {
        if (!parser.parse(data, sizeof(data), p, stream, sizeof(stream), top))
            return false;
        assert(nvValidateH264(p, stream, p.offsets[p.sliceCount], recovery));
        recovery = nvH264NextRecovery(p, recovery);
        return true;
    };
    const uint8_t intra[] = {0, 0, 1, 0x41, 0xba, 0x61, 0x63};
    const uint8_t inter[] = {0, 0, 1, 0x41, 0xeb, 0xcd, 0x4d, 0x2d, 0x8f};
    const uint8_t duplicate[] = {0, 0, 1, 0x41, 0xeb, 0xcd, 0x4d, 0x3d, 0x8f};
    const uint8_t badRef[] = {0, 0, 1, 0x41, 0xeb, 0xca, 0x2c, 0x7f};
    const uint8_t late[] = {0, 0, 1, 0x41, 0xed, 0xed, 0x4f, 0x63};
    const uint8_t idr[] = {0, 0, 1, 0x65, 0xb8, 0x40, 0x58, 0xff};
    const uint8_t wrapped[] = {0, 0, 1, 0x41, 0xee, 0x2c, 0xb1, 0xff};
    const uint8_t jump[] = {0, 0, 1, 0x41, 0xbc, 0x11, 0x63};
    assert(!decode(inter, -4));
    assert(!decode(intra, -7));
    assert(decode(intra, -8) && !p.refCount && !p.idr && recovery == 1);
    assert(!decode(badRef, -4));
    assert(!decode(duplicate, -4));
    assert(decode(inter, -4) && p.refCount == 1 && recovery == 2);
    assert(!nvValidateH264(p, stream, p.offsets[p.sliceCount], 0));
    assert(decode(late, -2) && recovery == 0);
    assert(decode(wrapped, 2));
    assert(decode(jump, 36) && !p.refCount);
    assert(decode(idr, 0) && !recovery && !p.refCount);
    assert(decode(intra, 24) && !p.refCount);
    assert(decode(inter, 28) && p.refCount == 1);
    const uint8_t restart[] = {0, 0, 1, 0x41, 0xba, 0x62, 0xa9, 0x6c, 0x7f};
    assert(decode(restart, -8) && !p.refCount && recovery == 1);
    parser = NVVAH264 {};
    sps[0x400 / 4 + 2] = 2;
    assert(parser.configureAVD(sps, pps));
    const uint8_t type2I[] = {0, 0, 1, 0x41, 0xbf, 0xac, 0x7f};
    const uint8_t type2P[] = {0, 0, 1, 0x41, 0xe1, 0x96, 0x3f};
    assert(!decode(type2I, 61));
    assert(!decode(type2I, 60));
    assert(decode(type2I, 62) && !p.refCount);
    assert(decode(type2P, 64) && p.refCount == 1);
}

int main() {
    testH264Recovery();
    testMatrix();
    testH264Layout();
    return 0;
}
