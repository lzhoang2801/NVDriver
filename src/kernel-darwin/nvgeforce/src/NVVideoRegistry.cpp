//
// NVVideoRegistry.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <libkern/libkern.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>

#include "NVGeForce/NVVideoCapabilities.hpp"
#include "NVGeForce/NVVideoRegistry.hpp"

static OSDictionary *capabilities(const NVVideoRegistryCodec &entry, const char *levelKey = "VTMaxDecodeLevel") {
    OSDictionary *root = OSDictionary::withCapacity(2);
    OSArray *profiles = OSArray::withCapacity(entry.profileCount);
    OSDictionary *details = entry.maxLevel ? OSDictionary::withCapacity(entry.profileCount) : nullptr;
    bool ok = root && profiles && (!entry.maxLevel || details);
    for (unsigned i = 0; ok && i < entry.profileCount; ++i) {
        OSNumber *profile = OSNumber::withNumber(static_cast<uint64_t>(entry.profiles[i]), 32);
        ok = profile && profiles->setObject(profile);
        if (ok && details) {
            char key[4];
            snprintf(key, sizeof(key), "%u", static_cast<unsigned>(entry.profiles[i]));
            OSDictionary *level = OSDictionary::withCapacity(1);
            OSNumber *value = OSNumber::withNumber(static_cast<uint64_t>(entry.maxLevel), 32);
            ok = level && value && level->setObject(levelKey, value) && details->setObject(key, level);
            OSSafeReleaseNULL(value);
            OSSafeReleaseNULL(level);
        }
        OSSafeReleaseNULL(profile);
    }
    ok = ok &&
         root->setObject("VTSupportedProfileArray", profiles) &&
         (!details || root->setObject("VTPerProfileDetails", details));
    OSSafeReleaseNULL(profiles);
    OSSafeReleaseNULL(details);
    if (!ok)
        OSSafeReleaseNULL(root);
    return root;
}

void nvVideoPublishDecodeProperties(IORegistryEntry *node, uint32_t arch, uint32_t decodeClass) {
    if (!node)
        return;
    const uint32_t supported = nvVideoImplementedDecodeMask(arch, decodeClass);
    uint32_t mask = supported & kNVVideoCodecH264;
    for (const auto &entry : kNVVideoRegistryCodecs) {
        auto *caps = (supported & entry.codec) ? capabilities(entry) : nullptr;
        if (caps && node->setProperty(entry.capsKey, caps) && node->setProperty(entry.flagKey, entry.flagValue)) {
            mask |= entry.codec;
        } else {
            node->removeProperty(entry.flagKey);
            node->removeProperty(entry.capsKey);
        }
        OSSafeReleaseNULL(caps);
    }
    if (!node->setProperty("NVVideoDecodeMask", static_cast<uint64_t>(mask), 32)) {
        node->removeProperty("NVVideoDecodeMask");
        for (const auto &entry : kNVVideoRegistryCodecs) {
            node->removeProperty(entry.flagKey);
            node->removeProperty(entry.capsKey);
        }
    }
}

static bool setRatings(OSDictionary *caps) {
    OSNumber *rating = OSNumber::withNumber(100ULL, 32);
    OSNumber *quality = OSNumber::withNumber(80ULL, 32);
    const bool ok =
        rating && quality && caps->setObject("VTRating", rating) && caps->setObject("VTQualityRating", quality);
    OSSafeReleaseNULL(quality);
    OSSafeReleaseNULL(rating);
    return ok;
}

void nvVideoPublishEncodeProperties(IORegistryEntry *node, uint32_t arch, uint32_t encodeClass) {
    if (!node)
        return;
    const uint32_t supported = nvVideoImplementedEncodeMask(arch, encodeClass);
    uint32_t mask = 0;
    constexpr NVVideoRegistryCodec hevc {
        kNVVideoCodecHEVC, "IOGVAHEVCEncode", "2", "IOGVAHEVCEncodeCapabilities", {1, 2}, 2, 156};
    auto *originalCodec = node->copyProperty("IOGVACodec");
    auto *profiles = (supported & hevc.codec) ? capabilities(hevc, "VTMaxEncodeLevel") : nullptr;
    if (profiles &&
        setRatings(profiles) &&
        node->setProperty(hevc.capsKey, profiles) &&
        node->setProperty(hevc.flagKey, hevc.flagValue) &&
        node->setProperty("IOGVACodec", "NVDEC-AMD2")) {
        mask |= hevc.codec;
    } else {
        node->removeProperty(hevc.flagKey);
        node->removeProperty(hevc.capsKey);
    }
    OSSafeReleaseNULL(profiles);
    auto *caps = (supported & kNVVideoCodecH264) ? OSDictionary::withCapacity(2) : nullptr;
    if (caps && setRatings(caps) && node->setProperty("IOGVAH264EncodeCapabilities", caps))
        mask |= kNVVideoCodecH264;
    else
        node->removeProperty("IOGVAH264EncodeCapabilities");
    OSSafeReleaseNULL(caps);
    if (!node->setProperty("NVVideoEncodeMask", static_cast<uint64_t>(mask), 32)) {
        node->removeProperty("NVVideoEncodeMask");
        node->removeProperty("IOGVAH264EncodeCapabilities");
        node->removeProperty(hevc.flagKey);
        node->removeProperty(hevc.capsKey);
        if ((mask & hevc.codec) && (!originalCodec || !node->setProperty("IOGVACodec", originalCodec)))
            node->removeProperty("IOGVACodec");
    }
    OSSafeReleaseNULL(originalCodec);
}

bool nvVideoPublishAV1Properties(IORegistryEntry *node) {
    constexpr uint16_t kAV1Level6_0 = 16;
    constexpr NVVideoRegistryCodec av1 {
        kNVVideoCodecAV1, nullptr, nullptr, "IOAVDAV1DecodeCapabilities", {0}, 1, kAV1Level6_0};
    auto *caps = capabilities(av1);
    auto *rating = OSNumber::withNumber(400ULL, 32);
    const bool ok = caps &&
                    rating &&
                    caps->setObject("VTRating", rating) &&
                    node->setProperty("IOUserClientClass", "AppleAVDUserClient") &&
                    node->setProperty("AVCSupported", 1ULL << 40, 64) &&
                    node->setProperty(av1.capsKey, caps);
    OSSafeReleaseNULL(rating);
    OSSafeReleaseNULL(caps);
    return ok;
}
