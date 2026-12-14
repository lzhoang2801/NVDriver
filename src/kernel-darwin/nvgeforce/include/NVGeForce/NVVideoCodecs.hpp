#ifndef nvgeforce_nvvideocodecs_hpp
#define nvgeforce_nvvideocodecs_hpp

#include <stddef.h>
#include <stdint.h>
#include <NVRMOpen/NVRMOpenKPI.h>

enum NVVideoCodec : uint32_t {
    kNVVideoCodecH264 = 1U << 0,
    kNVVideoCodecHEVC = 1U << 1,
    kNVVideoCodecVP8 = 1U << 2,
    kNVVideoCodecVP9 = 1U << 3,
    kNVVideoCodecAV1 = 1U << 4,
};

static inline bool nvVideoDecodeSupported(uint32_t arch, uint32_t decodeClass, uint32_t codec) {
    if (!decodeClass)
        return false;
    if (codec == kNVVideoCodecAV1)
        return arch == NVRM_ARCH_AMPERE || arch == NVRM_ARCH_ADA || arch == NVRM_ARCH_BLACKWELL;
    return arch == NVRM_ARCH_TURING || arch == NVRM_ARCH_AMPERE || arch == NVRM_ARCH_ADA ||
           arch == NVRM_ARCH_BLACKWELL;
}

enum class NVEncodeLayoutID { Ada82, Tu10x };
enum class NVEncodeMethods { C9B7, C4B7 };

struct NVVideoEncodeClass {
    uint32_t arch, cls, magic, mask;
    NVEncodeLayoutID layout;
    NVEncodeMethods methods;
};

static constexpr NVVideoEncodeClass kNVVideoEncodeClasses[] = {
    {NVRM_ARCH_ADA, 0xc9b7, 0xc9b70006, kNVVideoCodecH264 | kNVVideoCodecHEVC,
     NVEncodeLayoutID::Ada82, NVEncodeMethods::C9B7},
    {NVRM_ARCH_TURING, 0xc4b7, 0xc4b70006, kNVVideoCodecH264 | kNVVideoCodecHEVC,
     NVEncodeLayoutID::Tu10x, NVEncodeMethods::C4B7},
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
    return codec && !(codec & (codec - 1)) && (nvVideoImplementedEncodeMask(arch, cls) & codec);
}

static constexpr uint32_t kNVVideoImplementedDecode = kNVVideoCodecH264 | kNVVideoCodecHEVC | kNVVideoCodecVP9;

static inline uint32_t nvVideoImplementedDecodeMask(uint32_t arch, uint32_t decodeClass) {
    uint32_t mask = 0;
    for (uint32_t codec = 1; codec <= kNVVideoCodecAV1; codec <<= 1)
        if ((kNVVideoImplementedDecode & codec) && nvVideoDecodeSupported(arch, decodeClass, codec))
            mask |= codec;
    return mask;
}

static inline bool nvVideoSingleCodec(uint32_t codec) { return codec && !(codec & (codec - 1)); }

static inline bool nvVideoNeedsIntraTop(uint32_t decodeClass) { return decodeClass >= 0xc7b0U; }

static inline uint32_t nvVideoDecodeMask(uint32_t arch, uint32_t decodeClass) {
    uint32_t mask = 0;
    const uint32_t codecs[] = {kNVVideoCodecH264, kNVVideoCodecHEVC, kNVVideoCodecVP8, kNVVideoCodecVP9,
                               kNVVideoCodecAV1};
    for (unsigned i = 0; i < sizeof(codecs) / sizeof(codecs[0]); ++i) {
        const uint32_t codec = codecs[i];
        if (nvVideoDecodeSupported(arch, decodeClass, codec))
            mask |= codec;
    }
    return mask;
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

static constexpr NVVideoRegistryCodec kNVVideoRegistryCodecs[] = {
    {kNVVideoCodecHEVC, "IOGVAHEVCDecode", "1", "IOGVAHEVCDecodeCapabilities", {1, 2, 0, 0}, 2, 153},
    {kNVVideoCodecVP9, "IOGVAXDecode", "1", "IOGVAVP9DecodeCapabilities", {0, 2, 0, 0}, 2, 0},
};

#endif
