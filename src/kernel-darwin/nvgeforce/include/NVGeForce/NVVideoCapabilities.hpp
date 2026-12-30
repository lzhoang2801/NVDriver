//
// NVVideoCapabilities.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideocapabilities_hpp
#define nvgeforce_nvvideocapabilities_hpp

#include "NVVideoABI.hpp"
#include "../../../nvrm-os/include/NVRMOpen/NVRMOpenKPI.h"

static constexpr uint32_t kNVVideoGvaDecode = kNVVideoCodecH264 | kNVVideoCodecHEVC | kNVVideoCodecVP9;

static inline bool nvVideoSingleCodec(uint32_t codec) { return codec && !(codec & (codec - 1)); }

static inline bool nvVideoNeedsD1Extension(uint32_t cls) { return cls == 0xd1b0; }

static inline bool nvVideoNeedsCfScratch(uint32_t cls) { return cls == 0xcfb0 || nvVideoNeedsD1Extension(cls); }

static inline bool nvVideoUsesNewH264(uint32_t cls) {
    return cls == 0xcdb0 || cls == 0xceb0 || nvVideoNeedsCfScratch(cls);
}

static inline uint8_t nvVideoGobKind(unsigned elementBytes) {
    return elementBytes == 1 ? 1 : elementBytes == 2 ? 2 : 0;
}

static inline uint8_t nvVideoPlaneKinds(unsigned bps) { return nvVideoGobKind(bps) | (nvVideoGobKind(2 * bps) << 2); }

static inline uint8_t nvVideoFormat(unsigned bps) { return bps == 2 ? 3 : 0; }

static inline size_t nvVideoGobOffset(unsigned kind, size_t x, size_t y, size_t pitch) {
    const size_t tile = (y / 16) * pitch * 16 + (x / 64) * 1024 + ((y / 8) % 2) * 512;
    x %= 64;
    y %= 8;
    if (kind == 1)
        return tile + (x / 8) * 64 + y * 8 + x % 8;
    if (kind == 2)
        return tile + (x / 16) * 128 + y * 16 + x % 16;
    return tile + (x & 32) * 8 + (x & 16) * 4 + (y & 4) * 32 + (y & 3) * 16 + x % 16;
}

static inline uint32_t nvVideoImplementedDecodeMask(uint32_t arch, uint32_t decodeClass) {
    constexpr uint32_t av1 = kNVVideoGvaDecode | kNVVideoCodecAV1;
    switch (arch) {
    case NVRM_ARCH_TURING:
        return decodeClass == 0xc4b0 ? kNVVideoGvaDecode : 0;
    case NVRM_ARCH_AMPERE:
        if (decodeClass == 0xc6b0)
            return kNVVideoGvaDecode;
        return decodeClass == 0xc7b0 ? av1 : 0;
    case NVRM_ARCH_ADA:
        return decodeClass == 0xc9b0 ? av1 : 0;
    case NVRM_ARCH_BLACKWELL:
        return nvVideoUsesNewH264(decodeClass) ? av1 : 0;
    default:
        return 0;
    }
}

static inline bool nvVideoDecodeSupported(uint32_t arch, uint32_t cls, uint32_t codec) {
    return nvVideoSingleCodec(codec) && (nvVideoImplementedDecodeMask(arch, cls) & codec);
}

static inline bool nvVideoNeedsIntraTop(uint32_t cls) { return cls >= 0xc7b0U; }

enum class NVEncodeLayoutID { Tu10x, Ada82, BlackwellCf, BlackwellD1 };

struct NVVideoEncodeClass {
    uint32_t arch, cls, magic, mask;
    NVEncodeLayoutID layout;

    bool tu10x() const { return layout == NVEncodeLayoutID::Tu10x; }
    bool blackwellD1() const { return layout == NVEncodeLayoutID::BlackwellD1; }
    bool blackwellCf() const { return layout == NVEncodeLayoutID::BlackwellCf || blackwellD1(); }
    uint32_t payload(uint32_t frame) const { return tu10x() ? frame + 1 : 1; }
    uint32_t index(uint32_t frame, uint32_t number) const { return tu10x() ? number : frame; }
};

static constexpr NVVideoEncodeClass kNVVideoEncodeClasses[] {
    {NVRM_ARCH_BLACKWELL, 0xd1b7, 0xd1b70006, kNVVideoCodecH264 | kNVVideoCodecHEVC, NVEncodeLayoutID::BlackwellD1},
    {NVRM_ARCH_BLACKWELL, 0xcfb7, 0xcfb70006, kNVVideoCodecH264 | kNVVideoCodecHEVC, NVEncodeLayoutID::BlackwellCf},
    {NVRM_ARCH_BLACKWELL, 0xceb7, 0xceb70006, kNVVideoCodecH264 | kNVVideoCodecHEVC, NVEncodeLayoutID::Ada82},
    {NVRM_ARCH_ADA, 0xc9b7, 0xc9b70006, kNVVideoCodecH264 | kNVVideoCodecHEVC, NVEncodeLayoutID::Ada82},
    {NVRM_ARCH_AMPERE, 0xc7b7, 0xc7b70006, kNVVideoCodecH264 | kNVVideoCodecHEVC, NVEncodeLayoutID::Tu10x},
    {NVRM_ARCH_TURING, 0xc4b7, 0xc4b70006, kNVVideoCodecH264 | kNVVideoCodecHEVC, NVEncodeLayoutID::Tu10x},
};

static inline const NVVideoEncodeClass *nvVideoEncodeClass(uint32_t cls) {
    for (const auto &entry : kNVVideoEncodeClasses)
        if (entry.cls == cls)
            return &entry;
    return nullptr;
}

static inline uint32_t nvVideoImplementedEncodeMask(uint32_t arch, uint32_t cls) {
    const auto *entry = nvVideoEncodeClass(cls);
    return entry && arch == entry->arch ? entry->mask : 0;
}

static inline bool nvVideoEncodeSupported(uint32_t arch, uint32_t cls, uint32_t codec) {
    return nvVideoSingleCodec(codec) && (nvVideoImplementedEncodeMask(arch, cls) & codec);
}

struct NVVideoRegistryCodec {
    uint32_t codec;
    const char *flagKey;
    const char *flagValue;
    const char *capsKey;
    uint8_t profiles[4];
    uint8_t profileCount;
    uint16_t maxLevel;
};

static constexpr NVVideoRegistryCodec kNVVideoRegistryCodecs[] {
    {kNVVideoCodecHEVC, "IOGVAHEVCDecode", "1", "IOGVAHEVCDecodeCapabilities", {1, 2, 0, 0}, 2, 180},
    {kNVVideoCodecVP9, "IOGVAXDecode", "1", "IOGVAVP9DecodeCapabilities", {0, 2, 0, 0}, 2, 0},
};

static inline uint32_t nvVp9MinDimension(uint32_t cls) { return cls == 0xc4b0U ? 65U : 16U; }

#endif
