//
// NVVideoRegistry.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>

#include "NVGeForce/NVVideoCodecs.hpp"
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
            char key[4] = {static_cast<char>('0' + entry.profiles[i]), 0, 0, 0};
            OSDictionary *level = OSDictionary::withCapacity(1);
            OSNumber *value = OSNumber::withNumber(static_cast<uint64_t>(entry.maxLevel), 32);
            ok = level && value && level->setObject(levelKey, value) && details->setObject(key, level);
            OSSafeReleaseNULL(value);
            OSSafeReleaseNULL(level);
        }
        OSSafeReleaseNULL(profile);
    }
    ok = ok && root->setObject("VTSupportedProfileArray", profiles) &&
         (!details || root->setObject("VTPerProfileDetails", details));
    OSSafeReleaseNULL(profiles);
    OSSafeReleaseNULL(details);
    if (!ok)
        OSSafeReleaseNULL(root);
    return root;
}

void nvVideoPublishDecodeProperties(IORegistryEntry *node, uint32_t arch, uint32_t decodeClass) {
    const uint32_t mask = nvVideoImplementedDecodeMask(arch, decodeClass);
    node->setProperty("NVVideoDecodeMask", static_cast<uint64_t>(mask), 32);
    for (const auto &entry : kNVVideoRegistryCodecs) {
        OSDictionary *caps = (mask & entry.codec) ? capabilities(entry) : nullptr;
        if (caps) {
            node->setProperty(entry.flagKey, entry.flagValue);
            node->setProperty(entry.capsKey, caps);
            caps->release();
        } else {
            node->removeProperty(entry.flagKey);
            node->removeProperty(entry.capsKey);
        }
    }
}

static bool setRatings(OSDictionary *caps) {
    OSNumber *rating = OSNumber::withNumber(100ULL, 32);
    OSNumber *quality = OSNumber::withNumber(80ULL, 32);
    const bool ok = rating && quality && caps->setObject("VTRating", rating) &&
                    caps->setObject("VTQualityRating", quality);
    OSSafeReleaseNULL(quality);
    OSSafeReleaseNULL(rating);
    return ok;
}

void nvVideoPublishEncodeProperties(IORegistryEntry *node, uint32_t arch, uint32_t encodeClass) {
    const uint32_t mask = nvVideoImplementedEncodeMask(arch, encodeClass);
    node->setProperty("NVVideoEncodeMask", static_cast<uint64_t>(mask), 32);
    constexpr NVVideoRegistryCodec hevc {
        kNVVideoCodecHEVC, "IOGVAHEVCEncode", "2", "IOGVAHEVCEncodeCapabilities", {1, 2}, 2, 156};
    OSDictionary *profiles = (mask & hevc.codec) ? capabilities(hevc, "VTMaxEncodeLevel") : nullptr;
    if (!profiles || !setRatings(profiles) || !node->setProperty(hevc.capsKey, profiles) ||
        !node->setProperty("IOGVACodec", "NVDEC-AMD2") || !node->setProperty(hevc.flagKey, hevc.flagValue)) {
        node->removeProperty(hevc.flagKey);
        node->removeProperty(hevc.capsKey);
    }
    OSSafeReleaseNULL(profiles);
    if (!(mask & kNVVideoCodecH264)) {
        node->removeProperty("IOGVAH264EncodeCapabilities");
        return;
    }
    OSDictionary *caps = OSDictionary::withCapacity(2);
    if (caps && setRatings(caps))
        node->setProperty("IOGVAH264EncodeCapabilities", caps);
    OSSafeReleaseNULL(caps);
}
