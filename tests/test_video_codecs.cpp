#include <assert.h>
#include <stdint.h>
#include <string.h>

#include <NVGeForce/NVVideoCodecs.hpp>
#include <NVGeForce/NVVideoH264.hpp>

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

int main() {
    testMatrix();
    testH264Layout();
    return 0;
}
