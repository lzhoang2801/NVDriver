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

static constexpr uint32_t kNVVideoImplementedDecode = kNVVideoCodecH264 | kNVVideoCodecHEVC | kNVVideoCodecVP9;

static inline bool nvVideoSingleCodec(uint32_t codec) { return codec && !(codec & (codec - 1)); }

static inline uint32_t nvVideoImplementedDecodeMask(uint32_t arch, uint32_t decodeClass) {
    if (!decodeClass)
        return 0;
    switch (arch) {
    case NVRM_ARCH_TURING:
        return kNVVideoImplementedDecode;
    case NVRM_ARCH_AMPERE:
    case NVRM_ARCH_ADA:
    case NVRM_ARCH_BLACKWELL:
        return kNVVideoImplementedDecode | (decodeClass >= 0xc7b0U ? kNVVideoCodecAV1 : 0U);
    default:
        return 0;
    }
}

static inline bool nvVideoDecodeSupported(uint32_t arch, uint32_t cls, uint32_t codec) {
    return nvVideoSingleCodec(codec) && (nvVideoImplementedDecodeMask(arch, cls) & codec);
}

static inline bool nvVideoNeedsIntraTop(uint32_t cls) { return cls >= 0xc7b0U; }

enum class NVEncodeLayoutID { Ada82, Tu10x };

struct NVVideoEncodeClass {
    uint32_t arch, cls, magic, mask;
    NVEncodeLayoutID layout;

    bool tu10x() const { return layout == NVEncodeLayoutID::Tu10x; }
    uint32_t payload(uint32_t frame) const { return tu10x() ? frame + 1 : 1; }
    uint32_t index(uint32_t frame, uint32_t number) const { return tu10x() ? number : frame; }
};

static constexpr NVVideoEncodeClass kNVVideoEncodeClasses[] {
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
    {kNVVideoCodecHEVC, "IOGVAHEVCDecode", "1", "IOGVAHEVCDecodeCapabilities", {1, 2, 0, 0}, 2, 153},
    {kNVVideoCodecVP9, "IOGVAXDecode", "1", "IOGVAVP9DecodeCapabilities", {0, 2, 0, 0}, 2, 0},
    {kNVVideoCodecAV1, "NVVideoAV1Decode", "1", "NVVideoAV1DecodeCapabilities", {0, 0, 0, 0}, 1, 17},
};

static inline uint32_t nvVp9MinDimension(uint32_t cls) { return cls == 0xc4b0U ? 65U : 16U; }

#endif
