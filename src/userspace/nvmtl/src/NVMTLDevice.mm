//
// NVMTLDevice.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"
#import <IOKit/IOKitKeys.h>
#import <objc/message.h>

#include "../../../NVGpuCapabilities.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>
#include <mach/mach.h>
#include <map>
#include <memory>
#include <objc/runtime.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static Class nvmtl_webkit_preferences_class;
static id nvmtl_webkit_video_feature;
static const void *nvmtl_webkit_video_key;
static id nvmtl_webkit_vp9_feature;
static const void *nvmtl_webkit_vp9_key;
static id nvmtl_webkit_filters_feature;
static const void *nvmtl_webkit_filters_key;
static void (*nvmtl_webkit_set_ephemeral_bool)(const void *, bool, const void *);
static uint64_t (*nvmtl_webkit_type_id)(const void *);
static uint64_t nvmtl_webkit_preferences_type_id;
static id (*nvmtl_webkit_get_preferences)(id, SEL);
static void (*nvmtl_webkit_set_preferences)(id, SEL, id);

static void nvmtl_register_vp9_supplemental_decoder(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        using RegisterFn = void (*)(uint32_t);
        auto fn = reinterpret_cast<RegisterFn>(dlsym(RTLD_DEFAULT, "VTRegisterSupplementalVideoDecoderIfAvailable"));
        if (!fn) {
            void *vt = dlopen("/System/Library/Frameworks/VideoToolbox.framework/VideoToolbox", RTLD_LAZY | RTLD_LOCAL);
            if (vt) {
                fn = reinterpret_cast<RegisterFn>(dlsym(vt, "VTRegisterSupplementalVideoDecoderIfAvailable"));
            }
        }
        if (fn) {
            fn('vp09');
        }
    });
}

static BOOL nvmtl_webkit_signature(Method method, const char *result, NSArray<NSString *> *arguments) {
    if (!method) {
        return NO;
    }
    NSMethodSignature *sig = [NSMethodSignature signatureWithObjCTypes:method_getTypeEncoding(method)];
    if (strcmp(sig.methodReturnType, result) != 0 || sig.numberOfArguments != arguments.count + 2u) {
        return NO;
    }
    for (NSUInteger i = 0u; i < arguments.count; ++i) {
        if (strcmp([sig getArgumentTypeAtIndex:i + 2u], arguments[i].UTF8String) != 0) {
            return NO;
        }
    }
    return YES;
}

static void nvmtl_webkit_apply(id preferences) {
    if (![NSThread isMainThread] || !nvmtl_webkit_preferences_class ||
        ![preferences isKindOfClass:nvmtl_webkit_preferences_class]) {
        return;
    }
    const void *ref = (__bridge const void *)preferences;
    if (nvmtl_webkit_type_id(ref) != nvmtl_webkit_preferences_type_id) {
        return;
    }
    SEL enabled = sel_registerName("_isEnabledForFeature:");
    if (nvmtl_webkit_video_feature &&
        !reinterpret_cast<BOOL (*)(id, SEL, id)>(objc_msgSend)(preferences, enabled, nvmtl_webkit_video_feature)) {
        nvmtl_webkit_set_ephemeral_bool(ref, true, nvmtl_webkit_video_key);
    }
    if (nvmtl_webkit_vp9_feature &&
        !reinterpret_cast<BOOL (*)(id, SEL, id)>(objc_msgSend)(preferences, enabled, nvmtl_webkit_vp9_feature)) {
        nvmtl_webkit_set_ephemeral_bool(ref, true, nvmtl_webkit_vp9_key);
    }
    if (nvmtl_webkit_filters_feature &&
        reinterpret_cast<BOOL (*)(id, SEL, id)>(objc_msgSend)(preferences, enabled, nvmtl_webkit_filters_feature)) {
        nvmtl_webkit_set_ephemeral_bool(ref, false, nvmtl_webkit_filters_key);
    }
}

static id nvmtl_webkit_preferences(id configuration, SEL selector) {
    id preferences = nvmtl_webkit_get_preferences(configuration, selector);
    nvmtl_webkit_apply(preferences);
    return preferences;
}

static void nvmtl_webkit_assign_preferences(id configuration, SEL selector, id preferences) {
    nvmtl_webkit_apply(preferences);
    nvmtl_webkit_set_preferences(configuration, selector, preferences);
}

static void nvmtl_webkit_visit_view(id view, Class webView) {
    if ([view isKindOfClass:webView]) {
        id configuration = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(view, sel_registerName("configuration"));
        (void)reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(configuration, sel_registerName("preferences"));
        return;
    }
    if ([view respondsToSelector:sel_registerName("subviews")]) {
        for (id child in reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(view, sel_registerName("subviews"))) {
            nvmtl_webkit_visit_view(child, webView);
        }
    }
}

static void nvmtl_webkit_install_on_main(BOOL enableVp9) {
    if (nvmtl_webkit_preferences_class) {
        return;
    }
    const char *videoOption = getenv("NVMTL_WEBKIT_STABLE_VIDEO");
    const char *vp9Option = getenv("NVMTL_WEBKIT_VP9");
    const char *filtersOption = getenv("NVMTL_WEBKIT_DISABLE_FILTERS");
    const BOOL video = !videoOption || strcmp(videoOption, "0") != 0;
    const BOOL vp9 = enableVp9 && (!vp9Option || strcmp(vp9Option, "0") != 0);
    const BOOL disableFilters = !filtersOption || strcmp(filtersOption, "0") != 0;
    if (!video && !vp9 && !disableFilters) {
        return;
    }
    Class preferences = objc_getClass("WKPreferences");
    Class configuration = objc_getClass("WKWebViewConfiguration");
    Class webView = objc_getClass("WKWebView");
    Class appClass = objc_getClass("NSApplication");
    SEL features = sel_registerName("_features");
    SEL getter = sel_registerName("preferences");
    SEL setter = sel_registerName("setPreferences:");
    Method getMethod = class_getInstanceMethod(configuration, getter);
    Method setMethod = class_getInstanceMethod(configuration, setter);
    if (!preferences || !configuration || !webView || !appClass ||
        !nvmtl_webkit_signature(class_getClassMethod(preferences, features), @encode(id), @[]) ||
        !nvmtl_webkit_signature(
            class_getInstanceMethod(preferences, sel_registerName("_isEnabledForFeature:")), @encode(BOOL), @[ @"@" ]) ||
        !nvmtl_webkit_signature(getMethod, @encode(id), @[]) ||
        !nvmtl_webkit_signature(setMethod, @encode(void), @[ @"@" ])) {
        return;
    }

    id feature = nil;
    id vp9Feature = nil;
    id filtersFeature = nil;
    for (id candidate in reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(preferences, features)) {
        if (!nvmtl_webkit_signature(class_getInstanceMethod([candidate class], sel_registerName("key")), @encode(id), @[])) {
            continue;
        }
        id key = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(candidate, sel_registerName("key"));
        if (![key isKindOfClass:[NSString class]]) {
            continue;
        }
        if (video && [key isEqualToString:@"MediaSourcePrefersDecompressionSession"]) {
            feature = candidate;
        }
        if (vp9 && [key isEqualToString:@"SWVPDecodersAlwaysEnabled"]) {
            vp9Feature = candidate;
        }
        if (disableFilters && [key isEqualToString:@"GraphicsContextFiltersEnabled"]) {
            filtersFeature = candidate;
        }
    }
    if (!feature && !vp9Feature && !filtersFeature) {
        return;
    }

    const char *path = class_getImageName(preferences);
    void *webkit = path ? dlopen(path, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD) : nullptr;
    if (!webkit) {
        return;
    }
    auto setBool = reinterpret_cast<void (*)(const void *, bool, const void *)>(
        dlsym(webkit, "WKPreferencesSetBoolValueForKeyForTesting"));
    auto makeString = reinterpret_cast<const void *(*)(const char *)>(dlsym(webkit, "WKStringCreateWithUTF8CString"));
    auto typeID = reinterpret_cast<uint64_t (*)(const void *)>(dlsym(webkit, "WKGetTypeID"));
    auto preferencesTypeID = reinterpret_cast<uint64_t (*)(void)>(dlsym(webkit, "WKPreferencesGetTypeID"));
    auto release = reinterpret_cast<void (*)(const void *)>(dlsym(webkit, "WKRelease"));
    if (!setBool || !makeString || !typeID || !preferencesTypeID || !release) {
        dlclose(webkit);
        return;
    }
    const void *key = feature ? makeString("MediaSourcePrefersDecompressionSession") : nullptr;
    const void *vp9Key = vp9Feature ? makeString("SWVPDecodersAlwaysEnabled") : nullptr;
    const void *filtersKey = filtersFeature ? makeString("GraphicsContextFiltersEnabled") : nullptr;
    if ((feature && !key) || (vp9Feature && !vp9Key) || (filtersFeature && !filtersKey)) {
        if (key) {
            release(key);
        }
        if (vp9Key) {
            release(vp9Key);
        }
        if (filtersKey) {
            release(filtersKey);
        }
        dlclose(webkit);
        return;
    }
    Dl_info info {};
    if (!dladdr(reinterpret_cast<const void *>(nvmtl_webkit_install_on_main), &info) || !info.dli_fname ||
        !dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE)) {
        if (key) {
            release(key);
        }
        if (vp9Key) {
            release(vp9Key);
        }
        if (filtersKey) {
            release(filtersKey);
        }
        dlclose(webkit);
        return;
    }
    nvmtl_webkit_preferences_class = preferences;
    nvmtl_webkit_video_feature = feature;
    nvmtl_webkit_video_key = key;
    nvmtl_webkit_vp9_feature = vp9Feature;
    nvmtl_webkit_vp9_key = vp9Key;
    nvmtl_webkit_filters_feature = filtersFeature;
    nvmtl_webkit_filters_key = filtersKey;
    nvmtl_webkit_set_ephemeral_bool = setBool;
    nvmtl_webkit_type_id = typeID;
    nvmtl_webkit_preferences_type_id = preferencesTypeID();
    nvmtl_webkit_get_preferences = reinterpret_cast<id (*)(id, SEL)>(method_getImplementation(getMethod));
    nvmtl_webkit_set_preferences = reinterpret_cast<void (*)(id, SEL, id)>(method_getImplementation(setMethod));
    if (!class_addMethod(configuration, getter, reinterpret_cast<IMP>(nvmtl_webkit_preferences), method_getTypeEncoding(getMethod))) {
        method_setImplementation(class_getInstanceMethod(configuration, getter), reinterpret_cast<IMP>(nvmtl_webkit_preferences));
    }
    if (!class_addMethod(configuration, setter, reinterpret_cast<IMP>(nvmtl_webkit_assign_preferences), method_getTypeEncoding(setMethod))) {
        method_setImplementation(class_getInstanceMethod(configuration, setter), reinterpret_cast<IMP>(nvmtl_webkit_assign_preferences));
    }
    id app = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(appClass, sel_registerName("sharedApplication"));
    for (id window in reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(app, sel_registerName("windows"))) {
        nvmtl_webkit_visit_view(reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(window, sel_registerName("contentView")), webView);
    }
}

static void nvmtl_webkit_install(BOOL hasHwVp9) {
    const char *prog = getprogname();
    NSString *bundle = [NSBundle mainBundle].bundleIdentifier;
    const BOOL isSafari = (prog && strcmp(prog, "Safari") == 0 && [bundle isEqualToString:@"com.apple.Safari"]);
    const BOOL isWebKitGpu = (prog && strcmp(prog, "com.apple.WebKit.GPU") == 0) ||
                             [bundle isEqualToString:@"com.apple.WebKit.GPU"];
    if (!isSafari && !isWebKitGpu) {
        return;
    }
    if (hasHwVp9) {
        nvmtl_register_vp9_supplemental_decoder();
    }
    if (!isSafari) {
        return;
    }
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dispatch_async(dispatch_get_main_queue(), ^{
            nvmtl_webkit_install_on_main(hasHwVp9);
        });
    });
}

// Work around a macOS 26 (Tahoe) QuartzCore partial-backdrop capture bug when a
// CABackdropLayer uses a fractional scale (e.g. Dock scale=0.5 on 1x displays or
// scale=0.25 on 2x displays). CA::OGL::capture_backdrop rounds odd dirty-rect edges
// outward to floor(x*scale)/scale and ceil(x*scale)/scale (e.g. 539 -> 538) when
// updating the persistent backdrop cache without expanding the preceding framebuffer
// redraw, so the bilinear copy blends 1 px of stale foreground icon outside the update
// rect into the blur pyramid and stamps persistent vertical streaks across the glass.
// Setting CA_BACKDROP_SCALE (debug value index 3, reciprocal integer divisor) to 1
// keeps backdrop captures 1:1 while preserving partial backdrop caching, idle/dirty
// bounds, and the half-resolution blur pyramid.
static bool nvmtl_try_set_ca_backdrop_scale_unity() {
    void *qc = dlopen("/System/Library/Frameworks/QuartzCore.framework/QuartzCore",
                      RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
    if (!qc) {
        return false;
    }
    constexpr uint32_t kCADebugValueBackdropScale = 3u;
    auto getVal = reinterpret_cast<float (*)(uint32_t)>(dlsym(qc, "CAGetDebugValueFloat"));
    auto setVal = reinterpret_cast<void (*)(uint32_t, float)>(dlsym(qc, "CASetDebugValueFloat"));
    if (!getVal || !setVal) {
        return true;
    }
    if (getVal(kCADebugValueBackdropScale) == 0.0f) {
        setVal(kCADebugValueBackdropScale, 1.0f);
    }
    return true;
}

static void nvmtl_windowserver_configure_backdrop_scale() {
    const char *prog = getprogname();
    if (!prog || strcmp(prog, "WindowServer") != 0) {
        return;
    }
    const char *env = getenv("NVMTL_BACKDROP_SCALE_WORKAROUND");
    if (env && strcmp(env, "0") == 0) {
        return;
    }
    const NSOperatingSystemVersion os = NSProcessInfo.processInfo.operatingSystemVersion;
    if (os.majorVersion != 26) {
        return;
    }
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        if (!nvmtl_try_set_ca_backdrop_scale_unity()) {
            dispatch_async(dispatch_get_main_queue(), ^{
                (void)nvmtl_try_set_ca_backdrop_scale_unity();
            });
        }
    });
}

static constexpr uint32_t kTicPoolCapacity = 61440u;
static constexpr uint32_t kTscPoolCapacity = 3840u;
static constexpr size_t kZeroPageOffset = 0x00000000u;
static constexpr size_t kDrawCb0Offset = 0x00001000u;
static constexpr size_t kTicPoolOffset = 0x00002000u;
static constexpr size_t kTscPoolOffset = 0x001E2000u;
static constexpr size_t kGfxInitSliceOffset = 0x00200000u;
static constexpr size_t kCompInitSliceOffset = 0x00202000u;
static constexpr size_t kChannelInitSliceBytes = 0x2000u;
static constexpr size_t kDescPoolBytes = 0x00204000u;
static constexpr size_t kShaderSlabSize = 0x01000000u;
static constexpr size_t kTransientSlabBytes = 0x00100000u;
static constexpr size_t kTransientBar1SlabBytes = 0x00040000u;
// Retain warm BAR1 upload slabs across idle boundaries to avoid mmap churn.
static constexpr size_t kIdleBar1Bytes = 4u * kTransientBar1SlabBytes;
static constexpr size_t kIdleBar1RebarBytes = 16u * kTransientBar1SlabBytes;
static constexpr uint64_t kRebarWcRingMinBytes = 512ull * 1024ull * 1024ull;
static constexpr size_t kTransientBar1MaxSlabBytes = 0x00400000u;
static constexpr size_t kTransientSysmemMaxSlabBytes = 0x01000000u;
static constexpr size_t kTransientPoolMaxBytes = 0x04000000u;

struct NVMTLRenderPsoCacheEntry {
    uint64_t keyHash = 0ull;
    const void *vsPtr = nullptr;
    const void *fsPtr = nullptr;
    uint32_t spiFlags = 0u;
    uint16_t lruPrev = 0xffffu;
    uint16_t lruNext = 0xffffu;
    uint16_t bucketNext = 0xffffu;
    MTLRenderPipelineDescriptor *descCopy = nil;
    NVMTLRenderPipelineState *pso = nil;
};

struct NVMTLRenderPsoCache {
    static constexpr uint16_t kMaxEntries = 512u;
    static constexpr size_t kBucketCount = 1024u;
    static constexpr uint16_t kNone = 0xffffu;

    std::vector<NVMTLRenderPsoCacheEntry> entries;
    std::vector<uint16_t> buckets;
    uint16_t head = kNone;
    uint16_t tail = kNone;

    void pushFront(uint16_t idx) {
        NVMTLRenderPsoCacheEntry &e = entries[idx];
        e.lruPrev = kNone;
        e.lruNext = head;
        if (head != kNone) {
            entries[head].lruPrev = idx;
        } else {
            tail = idx;
        }
        head = idx;
    }

    void unlinkLru(uint16_t idx) {
        NVMTLRenderPsoCacheEntry &e = entries[idx];
        if (e.lruPrev != kNone) {
            entries[e.lruPrev].lruNext = e.lruNext;
        } else {
            head = e.lruNext;
        }
        if (e.lruNext != kNone) {
            entries[e.lruNext].lruPrev = e.lruPrev;
        } else {
            tail = e.lruPrev;
        }
        e.lruPrev = kNone;
        e.lruNext = kNone;
    }

    void moveToFront(uint16_t idx) {
        if (idx == head) {
            return;
        }
        unlinkLru(idx);
        pushFront(idx);
    }

    void linkBucket(uint16_t idx) {
        const size_t b = static_cast<size_t>(entries[idx].keyHash & (kBucketCount - 1u));
        entries[idx].bucketNext = buckets[b];
        buckets[b] = idx;
    }

    void unlinkBucket(uint16_t idx) {
        const size_t b = static_cast<size_t>(entries[idx].keyHash & (kBucketCount - 1u));
        uint16_t *pp = &buckets[b];
        while (*pp != kNone) {
            if (*pp == idx) {
                *pp = entries[idx].bucketNext;
                entries[idx].bucketNext = kNone;
                return;
            }
            pp = &entries[*pp].bucketNext;
        }
    }

    NVMTLRenderPipelineState *find(uint64_t hash,
                                   const void *vsPtr,
                                   const void *fsPtr,
                                   uint32_t spiFlags,
                                   MTLRenderPipelineDescriptor *desc) {
        if (buckets.empty()) {
            return nil;
        }
        uint16_t idx = buckets[static_cast<size_t>(hash & (kBucketCount - 1u))];
        while (idx != kNone) {
            NVMTLRenderPsoCacheEntry &e = entries[idx];
            if (e.keyHash == hash && e.vsPtr == vsPtr && e.fsPtr == fsPtr && e.spiFlags == spiFlags &&
                [desc isEqual:e.descCopy]) {
                moveToFront(idx);
                return e.pso;
            }
            idx = e.bucketNext;
        }
        return nil;
    }

    void insert(uint64_t hash,
                const void *vsPtr,
                const void *fsPtr,
                uint32_t spiFlags,
                MTLRenderPipelineDescriptor *descCopy,
                NVMTLRenderPipelineState *pso,
                MTLRenderPipelineDescriptor *__strong *outEvictedDesc,
                NVMTLRenderPipelineState *__strong *outEvictedPso) {
        if (buckets.empty()) {
            buckets.assign(kBucketCount, kNone);
            entries.reserve(64u);
        }
        uint16_t idx = kNone;
        if (entries.size() < kMaxEntries) {
            idx = static_cast<uint16_t>(entries.size());
            entries.emplace_back();
            pushFront(idx);
        } else {
            idx = tail;
            NVMTLRenderPsoCacheEntry &victim = entries[idx];
            if (outEvictedDesc) {
                *outEvictedDesc = victim.descCopy;
            }
            if (outEvictedPso) {
                *outEvictedPso = victim.pso;
            }
            unlinkBucket(idx);
            moveToFront(idx);
        }
        NVMTLRenderPsoCacheEntry &slot = entries[idx];
        slot.keyHash = hash;
        slot.vsPtr = vsPtr;
        slot.fsPtr = fsPtr;
        slot.spiFlags = spiFlags;
        slot.descCopy = descCopy;
        slot.pso = pso;
        linkBucket(idx);
    }

    void takeAll(std::vector<NVMTLRenderPsoCacheEntry> &out) {
        out.swap(entries);
        buckets.clear();
        head = kNone;
        tail = kNone;
    }
};
static constexpr size_t kFenceSemPoolBytes = 64u * 1024u;
static constexpr uint32_t kFenceSemCapacity = kFenceSemPoolBytes / 4u;
static constexpr size_t kClampedTscCacheMax = 512u;

struct NVMTLTscKey {
    uint32_t bits[8];
    bool operator==(const NVMTLTscKey &o) const { return memcmp(bits, o.bits, sizeof(bits)) == 0; }
};

struct NVMTLTscKeyHash {
    size_t operator()(const NVMTLTscKey &k) const {
        uint64_t h = 14695981039346656037ull;
        for (uint32_t i = 0u; i < 8u; ++i) {
            h ^= k.bits[i];
            h *= 1099511628211ull;
        }
        return static_cast<size_t>(h);
    }
};

struct NVMTLGpuVaNode {
    uint64_t baseVa = 0u;
    uint64_t endVa = 0u;
    uint64_t length = 0u;
    void *rawPtr = nullptr;
    __weak id weakRes = nil;
    uint8_t priority = 0u;
    NVMTLGpuVaNode *prev = nullptr;
    NVMTLGpuVaNode *next = nullptr;
};

static void publishDescriptor(std::atomic<uint64_t> &generation) {
    // Drain WC stores before another thread observes the new descriptor generation.
    __builtin_ia32_sfence();
    generation.fetch_add(1u, std::memory_order_release);
}

static CFTypeRef copyIORegProperty(io_service_t port, CFStringRef key) {
    CFTypeRef mirror = IORegistryEntryCreateCFProperty(port, CFSTR("NVCLASS"), kCFAllocatorDefault, 0);
    CFTypeRef val = nullptr;
    if (mirror && CFGetTypeID(mirror) == CFDictionaryGetTypeID()) {
        val = CFDictionaryGetValue(static_cast<CFDictionaryRef>(mirror), key);
        if (val)
            CFRetain(val);
    }
    if (mirror)
        CFRelease(mirror);
    return val ? val : IORegistryEntryCreateCFProperty(port, key, kCFAllocatorDefault, 0);
}

static uint64_t readIORegU64(io_service_t port, CFStringRef key, uint64_t fallback) {
    if (port == IO_OBJECT_NULL) {
        return fallback;
    }
    CFTypeRef val = copyIORegProperty(port, key);
    if (!val) {
        return fallback;
    }
    uint64_t out = fallback;
    if (CFGetTypeID(val) == CFNumberGetTypeID()) {
        int64_t num = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberSInt64Type, &num)) {
            out = static_cast<uint64_t>(num);
        }
    } else if (CFGetTypeID(val) == CFDataGetTypeID()) {
        CFDataRef data = static_cast<CFDataRef>(val);
        if (CFDataGetLength(data) >= 8) {
            memcpy(&out, CFDataGetBytePtr(data), sizeof(out));
        } else if (CFDataGetLength(data) >= 4) {
            uint32_t v32 = 0u;
            memcpy(&v32, CFDataGetBytePtr(data), sizeof(v32));
            out = v32;
        }
    }
    CFRelease(val);
    return out;
}

static BOOL readIORegBool(io_service_t port, CFStringRef key, BOOL fallback) {
    if (port == IO_OBJECT_NULL) {
        return fallback;
    }
    CFTypeRef val = copyIORegProperty(port, key);
    if (!val) {
        return fallback;
    }
    BOOL out = fallback;
    if (CFGetTypeID(val) == CFBooleanGetTypeID()) {
        out = CFBooleanGetValue(static_cast<CFBooleanRef>(val)) ? YES : NO;
    }
    CFRelease(val);
    return out;
}

static uint32_t readIORegU32(io_service_t port, CFStringRef key, uint32_t fallback) {
    if (port == IO_OBJECT_NULL) {
        return fallback;
    }
    CFTypeRef val = copyIORegProperty(port, key);
    if (!val) {
        return fallback;
    }
    uint32_t out = fallback;
    if (CFGetTypeID(val) == CFNumberGetTypeID()) {
        uint64_t num = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberSInt64Type, &num)) {
            out = static_cast<uint32_t>(num);
        }
    } else if (CFGetTypeID(val) == CFDataGetTypeID()) {
        CFDataRef data = static_cast<CFDataRef>(val);
        if (CFDataGetLength(data) >= 4) {
            memcpy(&out, CFDataGetBytePtr(data), sizeof(out));
        }
    }
    CFRelease(val);
    return out;
}

static std::string readIORegString(io_service_t port, CFStringRef key, const char *fallback) {
    if (port == IO_OBJECT_NULL) {
        return fallback;
    }
    CFTypeRef val = copyIORegProperty(port, key);
    if (!val) {
        return fallback;
    }
    std::string out = fallback;
    if (CFGetTypeID(val) == CFStringGetTypeID()) {
        char buf[128] {};
        if (CFStringGetCString(static_cast<CFStringRef>(val), buf, sizeof(buf), kCFStringEncodingUTF8)) {
            out = buf;
        }
    }
    CFRelease(val);
    return out;
}

static size_t alignUp(size_t val, size_t align) {
    if (align <= 1u) {
        return val;
    }
    return (val + align - 1u) & ~(align - 1u);
}

static void attachProtocolByName(const char *className, const char *protoName) {
    Class cls = objc_lookUpClass(className);
    Protocol *proto = objc_getProtocol(protoName);
    if (cls && proto) {
        class_addProtocol(cls, proto);
    }
}

static void attachRuntimeMetalProtocols(void) {
    // MTLAddDevice release-asserts conformance to both MTLDevice and MTLDeviceSPI.
    attachProtocolByName("NVMTLDevice", "MTLDevice");
    attachProtocolByName("NVMTLDevice", "MTLDeviceSPI");
    attachProtocolByName("NVMTLCommandQueue", "MTLCommandQueue");
    attachProtocolByName("NVMTLCommandQueue", "MTLCommandQueueSPI");
    attachProtocolByName("NVMTLCommandBuffer", "MTLCommandBuffer");
    attachProtocolByName("NVMTLCommandBuffer", "MTLCommandBufferSPI");
    attachProtocolByName("NVMTLBuffer", "MTLBuffer");
    attachProtocolByName("NVMTLBuffer", "MTLBufferSPI");
    attachProtocolByName("NVMTLTexture", "MTLTexture");
    attachProtocolByName("NVMTLTexture", "MTLTextureSPI");
    attachProtocolByName("NVMTLTexture", "MTLTextureImplementation");
    attachProtocolByName("NVMTLRenderCommandEncoder", "MTLRenderCommandEncoder");
    attachProtocolByName("NVMTLRenderCommandEncoder", "MTLRenderCommandEncoderSPI");
    attachProtocolByName("NVMTLParallelRenderCommandEncoder", "MTLParallelRenderCommandEncoder");
    attachProtocolByName("NVMTLParallelRenderCommandEncoder", "MTLParallelRenderCommandEncoderSPI");
    attachProtocolByName("NVMTLComputeCommandEncoder", "MTLComputeCommandEncoder");
    attachProtocolByName("NVMTLComputeCommandEncoder", "MTLComputeCommandEncoderSPI");
    attachProtocolByName("NVMTLBlitCommandEncoder", "MTLBlitCommandEncoder");
    attachProtocolByName("NVMTLBlitCommandEncoder", "MTLBlitCommandEncoderSPI");
    attachProtocolByName("NVMTLHeap", "MTLHeap");
    attachProtocolByName("NVMTLHeap", "MTLHeapSPI");
    attachProtocolByName("NVMTLResidencySet", "MTLResidencySet");
    attachProtocolByName("NVMTLResidencySet", "MTLResidencySetSPI");
    attachProtocolByName("NVMTLFence", "MTLFence");
    attachProtocolByName("NVMTLFence", "MTLFenceSPI");
    attachProtocolByName("NVMTLCounter", "MTLCounter");
    attachProtocolByName("NVMTLCounterSet", "MTLCounterSet");
    attachProtocolByName("NVMTLCounterSampleBuffer", "MTLCounterSampleBuffer");
    attachProtocolByName("NVMTLCounterSampleBuffer", "MTLCounterSampleBufferSPI");
    attachProtocolByName("NVMTLArgumentEncoder", "MTLArgumentEncoder");
    attachProtocolByName("NVMTLArgumentEncoder", "MTLArgumentEncoderSPI");
    attachProtocolByName("NVMTLIndirectCommandBuffer", "MTLIndirectCommandBuffer");
    attachProtocolByName("NVMTLIndirectCommandBuffer", "MTLIndirectCommandBufferSPI");
    attachProtocolByName("NVMTLIndirectComputeCommand", "MTLIndirectComputeCommand");
    attachProtocolByName("NVMTLIndirectRenderCommand", "MTLIndirectRenderCommand");
    attachProtocolByName("NVMTLFunctionHandle", "MTLFunctionHandle");
    attachProtocolByName("NVMTLVisibleFunctionTable", "MTLVisibleFunctionTable");
    attachProtocolByName("NVMTLVisibleFunctionTable", "MTLVisibleFunctionTableSPI");
    attachProtocolByName("NVMTLDynamicLibrary", "MTLDynamicLibrary");
    attachProtocolByName("NVMTLDynamicLibrary", "MTLDynamicLibrarySPI");
    attachProtocolByName("NVMTLSamplerState", "MTLSamplerState");
    attachProtocolByName("NVMTLSamplerState", "MTLSamplerStateSPI");
    attachProtocolByName("NVMTLDepthStencilState", "MTLDepthStencilState");
    attachProtocolByName("NVMTLDepthStencilState", "MTLDepthStencilStateSPI");
    attachProtocolByName("NVMTLRenderPipelineState", "MTLRenderPipelineState");
    attachProtocolByName("NVMTLRenderPipelineState", "MTLRenderPipelineStateSPI");
    attachProtocolByName("NVMTLComputePipelineState", "MTLComputePipelineState");
    attachProtocolByName("NVMTLComputePipelineState", "MTLComputePipelineStateSPI");
    attachProtocolByName("NVMTLLibrary", "MTLLibrary");
    attachProtocolByName("NVMTLLibrary", "MTLLibrarySPI");
    attachProtocolByName("NVMTLFunction", "MTLFunction");
    attachProtocolByName("NVMTLFunction", "MTLFunctionSPI");
    attachProtocolByName("NVMTLBinaryArchive", "MTLBinaryArchive");
    attachProtocolByName("NVMTLBinaryArchive", "MTLBinaryArchiveSPI");
    attachProtocolByName("NVMTLPipelineLibrary", "MTLPipelineLibrary");
    attachProtocolByName("NVMTLPipelineLibrary", "MTLPipelineLibrarySPI");
    attachProtocolByName("NVMTLTensor", "MTLTensor");
    attachProtocolByName("NVMTLTensor", "MTLTensorSPI");
    attachProtocolByName("NVMTL4CommandQueue", "MTL4CommandQueue");
    attachProtocolByName("NVMTL4CommandQueue", "MTL4CommandQueueSPI");
    attachProtocolByName("NVMTL4CommandBuffer", "MTL4CommandBuffer");
    attachProtocolByName("NVMTL4CommandBuffer", "MTL4CommandBufferSPI");
    attachProtocolByName("NVMTL4ComputeCommandEncoder", "MTL4ComputeCommandEncoder");
    attachProtocolByName("NVMTL4ComputeCommandEncoder", "MTL4ComputeCommandEncoderSPI");
    attachProtocolByName("NVMTL4RenderCommandEncoder", "MTL4RenderCommandEncoder");
    attachProtocolByName("NVMTL4RenderCommandEncoder", "MTL4RenderCommandEncoderSPI");
    attachProtocolByName("NVMTL4ArgumentTable", "MTL4ArgumentTable");
    attachProtocolByName("NVMTL4ArgumentTable", "MTL4ArgumentTableSPI");
    attachProtocolByName("NVMTL4CommandAllocator", "MTL4CommandAllocator");
    attachProtocolByName("NVMTL4CommandAllocator", "MTL4CommandAllocatorSPI");
    attachProtocolByName("NVMTL4Compiler", "MTL4Compiler");
    attachProtocolByName("NVMTL4Compiler", "MTL4CompilerSPI");
}

// Apple's macOS 26 MetalTools -[MTLDebugDevice newResidencySetWithDescriptor:error:] hardcodes
// `[self supportsFamily:MTLGPUFamilyApple6]` (1006) instead of checking MTLGPUFamilyMetal4 or
// residency-set support. Without spoofing Apple GPU families, patch only the NVMTLDevice path
// while preserving full descriptor validation and MTLDebugResidencySet wrapping.
//
// Similarly, when MTL_SHADER_VALIDATION=1 runs on non-Apple GPUs, MetalTools wraps NVMTLDevice
// in MTLLegacySVDevice (Apple's closed-source Intel/AMD compiler-plugin shader validator):
//  1. MTLLegacySVBuffer::gpuAddress / handleForOffset: returns synthetic (bufferIndex << 40)
//     handles instead of real hardware GPUVAs, breaking Metal 4 raw GPUVA bindings.
//  2. MTLLegacySVComputeCommandEncoder / MTLLegacySVRenderCommandEncoder rewrites buffer slots
//     0..3 into Stage Argument Buffer slot[21] + report slot[2] + dispatch metadata slot[3] even
//     when NVMTLCompiler compiles uninstrumented AIR via libnvair2nak (debugInstrumentationData == nil).
// For NVMTL objects only, route MTLLegacySVBuffer::gpuAddress/handleForOffset: to underlyingGPUAddress
// and route MTLLegacySVCommandBuffer compute/render encoders to superclass MTLToolsCommandBuffer so
// API validation and Shader Validation sessions execute safely without GPU MMU hangs.
static IMP gOrigDebugNewResidencySetImp = nullptr;
static std::atomic<bool> gDebugResidencyCompatInstalled {false};
static IMP gOrigLegacySVBufGpuAddrImp = nullptr;
static IMP gOrigLegacySVBufHandleForOffImp = nullptr;
static IMP gOrigLegacySVCbCompDtImp = nullptr;
static IMP gOrigLegacySVCbCompDescImp = nullptr;
static IMP gOrigLegacySVCbRenderDescImp = nullptr;
static std::atomic<bool> gLegacySVCompatInstalled {false};
static IMP gOrigTexDescValidateImp = nullptr;
static std::atomic<bool> gTexDescValidateCompatInstalled {false};

static BOOL nvTexDescValidateWithDevice(id self, SEL _cmd, id device) {
    if (self && device) {
        id base = nvmtlUnwrapProxy(device);
        if (base && [base isKindOfClass:[NVMTLDevice class]]) {
            MTLTextureDescriptor *desc = static_cast<MTLTextureDescriptor *>(self);
            const uint64_t pf = static_cast<uint64_t>(desc.pixelFormat);
            MTLPixelFormat standin = MTLPixelFormatInvalid;
            switch (pf) {
            case 31u:  // MTLPixelFormatRG8Unorm_sRGB
                standin = MTLPixelFormatRG8Unorm;
                break;
            case 550u: // MTLPixelFormatRGB10A8_2P_XR10 (2-plane Apple-Silicon-only; reject cleanly instead of aborting)
            case 551u: // MTLPixelFormatRGB10A8_2P_XR10_sRGB
                return NO;
            case 552u: // MTLPixelFormatBGRA10_XR
            case 553u: // MTLPixelFormatBGRA10_XR_sRGB
                standin = MTLPixelFormatRGBA16Unorm;
                break;
            case 554u: // MTLPixelFormatBGR10_XR
            case 555u: // MTLPixelFormatBGR10_XR_sRGB
                standin = MTLPixelFormatBGR10A2Unorm;
                break;
            default:
                break;
            }
            if (standin != MTLPixelFormatInvalid && gOrigTexDescValidateImp) {
                MTLTextureDescriptor *proxy = [desc copy];
                proxy.pixelFormat = standin;
                return reinterpret_cast<BOOL (*)(id, SEL, id)>(gOrigTexDescValidateImp)(proxy, _cmd, device);
            }
        }
    }
    return gOrigTexDescValidateImp
               ? reinterpret_cast<BOOL (*)(id, SEL, id)>(gOrigTexDescValidateImp)(self, _cmd, device)
               : YES;
}

static id nvDebugDeviceNewResidencySet(id self, SEL _cmd, id descriptor, NSError *__autoreleasing *error)
    NS_RETURNS_RETAINED {
    id base = nvmtlUnwrapProxy(self);
    if (base && [base isKindOfClass:[NVMTLDevice class]] &&
        [static_cast<NVMTLDevice *>(base) supportsResidencySets]) {
        if (!descriptor) {
            if (error) {
                *error = [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                             code:MTLCommandBufferErrorInternal
                                         userInfo:@{NSLocalizedDescriptionKey : @"Residency set descriptor must not be nil"}];
            }
            return nil;
        }
        SEL baseSel = sel_registerName("baseObject");
        id innerDev = [self respondsToSelector:baseSel]
                          ? reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(self, baseSel)
                          : base;
        id rs = nil;
        if (@available(macOS 15.0, *)) {
            if (innerDev) {
                rs = [innerDev newResidencySetWithDescriptor:descriptor error:error];
            }
        }
        if (!rs) {
            return nil;
        }
        Class dbgRsCls = objc_lookUpClass("MTLDebugResidencySet");
        SEL initSel = sel_registerName("initWithResidencySet:device:");
        if (dbgRsCls && [dbgRsCls instancesRespondToSelector:initSel]) {
            id rawAlloc = [dbgRsCls alloc];
            id wrapped = (__bridge_transfer id)reinterpret_cast<void *(*)(void *, SEL, id, id)>(objc_msgSend)(
                (__bridge_retained void *)rawAlloc, initSel, rs, self);
            if (wrapped) {
                return wrapped;
            }
        }
        return rs;
    }
    if (gOrigDebugNewResidencySetImp) {
        return (__bridge_transfer id)reinterpret_cast<void *(*)(id, SEL, id, NSError *__autoreleasing *)>(
            gOrigDebugNewResidencySetImp)(self, _cmd, descriptor, error);
    }
    return nil;
}

static uint64_t nvLegacySVBufGpuAddress(id self, SEL _cmd) {
    id base = nvmtlUnwrapProxy(self);
    if (base && [base isKindOfClass:[NVMTLBuffer class]]) {
        SEL uSel = sel_registerName("underlyingGPUAddress");
        if ([self respondsToSelector:uSel]) {
            return reinterpret_cast<uint64_t (*)(id, SEL)>(objc_msgSend)(self, uSel);
        }
        return [static_cast<NVMTLBuffer *>(base) gpuAddress];
    }
    return gOrigLegacySVBufGpuAddrImp
               ? reinterpret_cast<uint64_t (*)(id, SEL)>(gOrigLegacySVBufGpuAddrImp)(self, _cmd)
               : 0u;
}

static uint64_t nvLegacySVBufHandleForOffset(id self, SEL _cmd, NSUInteger offset) {
    id base = nvmtlUnwrapProxy(self);
    if (base && [base isKindOfClass:[NVMTLBuffer class]]) {
        SEL uSel = sel_registerName("underlyingGPUAddress");
        uint64_t va = [self respondsToSelector:uSel]
                          ? reinterpret_cast<uint64_t (*)(id, SEL)>(objc_msgSend)(self, uSel)
                          : [static_cast<NVMTLBuffer *>(base) gpuAddress];
        return va ? (va + static_cast<uint64_t>(offset)) : 0u;
    }
    return gOrigLegacySVBufHandleForOffImp
               ? reinterpret_cast<uint64_t (*)(id, SEL, NSUInteger)>(gOrigLegacySVBufHandleForOffImp)(self, _cmd, offset)
               : 0u;
}

static id nvLegacySVCbComputeWithDispatchType(id self, SEL _cmd, MTLDispatchType dispatchType) {
    id base = nvmtlUnwrapProxy(self);
    if (base && [base isKindOfClass:[NVMTLCommandBuffer class]]) {
        Class toolsCbCls = objc_lookUpClass("MTLToolsCommandBuffer");
        IMP superImp = toolsCbCls ? class_getMethodImplementation(toolsCbCls, _cmd) : nullptr;
        if (superImp) {
            return reinterpret_cast<id (*)(id, SEL, MTLDispatchType)>(superImp)(self, _cmd, dispatchType);
        }
    }
    return gOrigLegacySVCbCompDtImp
               ? reinterpret_cast<id (*)(id, SEL, MTLDispatchType)>(gOrigLegacySVCbCompDtImp)(self, _cmd, dispatchType)
               : nil;
}

static id nvLegacySVCbComputeWithDescriptor(id self, SEL _cmd, id descriptor) {
    id base = nvmtlUnwrapProxy(self);
    if (base && [base isKindOfClass:[NVMTLCommandBuffer class]]) {
        Class toolsCbCls = objc_lookUpClass("MTLToolsCommandBuffer");
        IMP superImp = toolsCbCls ? class_getMethodImplementation(toolsCbCls, _cmd) : nullptr;
        if (superImp) {
            return reinterpret_cast<id (*)(id, SEL, id)>(superImp)(self, _cmd, descriptor);
        }
    }
    return gOrigLegacySVCbCompDescImp
               ? reinterpret_cast<id (*)(id, SEL, id)>(gOrigLegacySVCbCompDescImp)(self, _cmd, descriptor)
               : nil;
}

static id nvLegacySVCbRenderWithDescriptor(id self, SEL _cmd, id descriptor) {
    id base = nvmtlUnwrapProxy(self);
    if (base && [base isKindOfClass:[NVMTLCommandBuffer class]]) {
        Class toolsCbCls = objc_lookUpClass("MTLToolsCommandBuffer");
        IMP superImp = toolsCbCls ? class_getMethodImplementation(toolsCbCls, _cmd) : nullptr;
        if (superImp) {
            return reinterpret_cast<id (*)(id, SEL, id)>(superImp)(self, _cmd, descriptor);
        }
    }
    return gOrigLegacySVCbRenderDescImp
               ? reinterpret_cast<id (*)(id, SEL, id)>(gOrigLegacySVCbRenderDescImp)(self, _cmd, descriptor)
               : nil;
}

static void installDebugResidencySetCompatIfLoaded(void) {
    if (!gDebugResidencyCompatInstalled.load(std::memory_order_acquire)) {
        Class dbgDevCls = objc_lookUpClass("MTLDebugDevice");
        if (dbgDevCls) {
            static std::mutex sPatchLock;
            std::lock_guard<std::mutex> lock(sPatchLock);
            if (!gDebugResidencyCompatInstalled.load(std::memory_order_relaxed)) {
                SEL sel = sel_registerName("newResidencySetWithDescriptor:error:");
                Method m = class_getInstanceMethod(dbgDevCls, sel);
                if (m) {
                    IMP orig = method_getImplementation(m);
                    if (orig && orig != reinterpret_cast<IMP>(nvDebugDeviceNewResidencySet)) {
                        gOrigDebugNewResidencySetImp = orig;
                        method_setImplementation(m, reinterpret_cast<IMP>(nvDebugDeviceNewResidencySet));
                    }
                    gDebugResidencyCompatInstalled.store(true, std::memory_order_release);
                }
            }
        }
    }
    if (!gLegacySVCompatInstalled.load(std::memory_order_acquire)) {
        Class svBufCls = objc_lookUpClass("MTLLegacySVBuffer");
        Class svCbCls = objc_lookUpClass("MTLLegacySVCommandBuffer");
        if (svBufCls && svCbCls) {
            static std::mutex sSvPatchLock;
            std::lock_guard<std::mutex> lock(sSvPatchLock);
            if (!gLegacySVCompatInstalled.load(std::memory_order_relaxed)) {
                auto patch = [](Class cls, const char *selName, IMP repl, IMP *outOrig) {
                    Method m = class_getInstanceMethod(cls, sel_registerName(selName));
                    if (m) {
                        IMP orig = method_getImplementation(m);
                        if (orig && orig != repl) {
                            *outOrig = orig;
                            method_setImplementation(m, repl);
                        }
                    }
                };
                patch(svBufCls, "gpuAddress", reinterpret_cast<IMP>(nvLegacySVBufGpuAddress), &gOrigLegacySVBufGpuAddrImp);
                patch(svBufCls, "handleForOffset:", reinterpret_cast<IMP>(nvLegacySVBufHandleForOffset), &gOrigLegacySVBufHandleForOffImp);
                patch(svCbCls, "computeCommandEncoderWithDispatchType:", reinterpret_cast<IMP>(nvLegacySVCbComputeWithDispatchType), &gOrigLegacySVCbCompDtImp);
                patch(svCbCls, "computeCommandEncoderWithDescriptor:", reinterpret_cast<IMP>(nvLegacySVCbComputeWithDescriptor), &gOrigLegacySVCbCompDescImp);
                patch(svCbCls, "renderCommandEncoderWithDescriptor:", reinterpret_cast<IMP>(nvLegacySVCbRenderWithDescriptor), &gOrigLegacySVCbRenderDescImp);
                gLegacySVCompatInstalled.store(true, std::memory_order_release);
            }
        }
    }
    if (!gTexDescValidateCompatInstalled.load(std::memory_order_acquire)) {
        Class tdCls = objc_lookUpClass("MTLTextureDescriptorInternal");
        if (tdCls) {
            static std::mutex sTdPatchLock;
            std::lock_guard<std::mutex> lock(sTdPatchLock);
            if (!gTexDescValidateCompatInstalled.load(std::memory_order_relaxed)) {
                Method m = class_getInstanceMethod(tdCls, sel_registerName("validateWithDevice:"));
                if (m) {
                    IMP orig = method_getImplementation(m);
                    if (orig && orig != reinterpret_cast<IMP>(nvTexDescValidateWithDevice)) {
                        gOrigTexDescValidateImp = orig;
                        method_setImplementation(m, reinterpret_cast<IMP>(nvTexDescValidateWithDevice));
                    }
                    gTexDescValidateCompatInstalled.store(true, std::memory_order_release);
                }
            }
        }
    }
}

static uint64_t nvmtlHashShaderUpload(const NVAirShaderResult &result, bool includeSph) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](const void *p, size_t n) {
        const auto *b = static_cast<const uint8_t *>(p);
        for (size_t i = 0u; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ull;
        }
    };
    const uint32_t meta[4] = {
        static_cast<uint32_t>(result.stage),
        includeSph ? 1u : 0u,
        (includeSph && result.has_gs_sph) ? 1u : 0u,
        result.code_size,
    };
    mix(meta, sizeof(meta));
    mix(&result.num_gprs, sizeof(result.num_gprs));
    mix(&result.smem_size, sizeof(result.smem_size));
    mix(result.local_size, sizeof(result.local_size));
    if (includeSph) {
        mix(result.sph, sizeof(result.sph));
        if (result.has_gs_sph) {
            mix(result.gs_sph, sizeof(result.gs_sph));
        }
    }
    mix(result.code, result.code_size);
    return h;
}

struct NVMTLShaderUpload {
    NSData *code;
    uint8_t sph[sizeof(NVAirShaderResult::sph)];
    uint8_t gsSph[sizeof(NVAirShaderResult::gs_sph)];
    uint64_t hash;
    uint32_t stage;
    uint32_t codeSize;
    bool includeSph;
    bool hasGsSph;
    NVMTLShaderCodeSlice slice;

    bool matches(const NVAirShaderResult &result, bool wantSph, uint64_t wantHash) const {
        const bool wantGsSph = wantSph && result.has_gs_sph;
        return slice.valid &&
               hash == wantHash &&
               includeSph == wantSph &&
               hasGsSph == wantGsSph &&
               stage == static_cast<uint32_t>(result.stage) &&
               codeSize == result.code_size &&
               slice.numGprs == result.num_gprs &&
               slice.smemSize == result.smem_size &&
               !memcmp(slice.localSize, result.local_size, sizeof(slice.localSize)) &&
               (!wantSph || !memcmp(sph, result.sph, sizeof(sph))) &&
               (!wantGsSph || !memcmp(gsSph, result.gs_sph, sizeof(gsSph))) &&
               !memcmp(code.bytes, result.code, result.code_size);
    }
};

@implementation NVMTLDevice {
    NVMTLDeviceInfo _hwInfo;
    NVAirCompiler *_airCompiler;
    uint32_t _cachedQmdBytes;
    std::string _cacheDir;
    NSString *_deviceName;
    NSString *_familyName;
    NSString *_architectureName;
    id _architecture;
    id _targetDeviceArchitecture;
    BOOL _metalAssertionsEnabled;
    bool _staticBar1;
    uint64_t _bar1WcRingCap;
    std::atomic<uint64_t> _internalBar1Bytes;
    BOOL _compressionSupported;
    std::atomic<bool> _descPoolReady;
    io_service_t _acceleratorPort;
    NVMTLBuffer *_statusPageBuffer;
    const NVSharedStatusPage *_statusPage;
    std::atomic<bool> _ioregResetGenDenied;
    id _nvConvContext;
    std::atomic<void *> _nvConvContextPtr;

    NVMTLBuffer *_descriptorBuffer;
    uint8_t *_descriptorCpu;
    uint64_t _descriptorGpu;
    uint32_t _gfxInitDwords;
    uint32_t _compInitDwords;

    std::mutex _poolLock;
    uint32_t _icbSlmBytesPerLane;
    uint32_t _icbCrsBytesPerWarp;
    std::deque<std::pair<uint64_t, uint32_t>> _freeTicSlots;
    uint32_t _nextTicSlot;
    std::unordered_map<uint32_t, __weak NVMTLTexture *> _ticSlotTextures;
    std::deque<std::pair<uint64_t, uint32_t>> _freeTscSlots;
    uint32_t _nextTscSlot;
    std::atomic<uint64_t> _ticPoolGeneration;
    std::atomic<uint64_t> _tscPoolGeneration;
    std::unordered_map<uint64_t, uint32_t> _inlineSamplerHandles;
    std::unordered_map<NVMTLTscKey, uint32_t, NVMTLTscKeyHash> _clampedTscHandles;
    NVMTLBuffer *_fenceSemBuffer;
    uint32_t *_fenceSemCpu;
    uint64_t _fenceSemGpu;
    uint32_t _nextFenceSemSlot;
    std::vector<uint32_t> _freeFenceSemSlots;
    dispatch_queue_t _pipelineCompileQueue;
    NSMutableArray<NVMTLBuffer *> *_shaderSlabs;
    NVMTLBuffer *_activeShaderSlab;
    uint8_t *_activeShaderCpu;
    uint64_t _activeShaderGpu;
    size_t _activeShaderCap;
    size_t _shaderCursor;
    BOOL _activeShaderIsPrivate;
    std::mutex _shaderUploadLock;
    NVMTLCommandQueue *_shaderUploadQueue;
    std::mutex _surfaceSyncLock;
    NVMTLCommandQueue *_surfaceSyncQueue;
    std::atomic<uint64_t> _shaderSlabGeneration;
    uint32_t _linearClampTscSlot;
    std::mutex _transientPoolLock;
    NSMutableArray<NVMTLBuffer *> *_freeTransientSlabs;
    size_t _freeTransientBytes;
    size_t _freeBar1TransientBytes;
    uint64_t _transientLastUsedNs;
    std::mutex _readbackPoolLock;
    NSMutableArray<NVMTLBuffer *> *_freeReadbackStages;
    std::mutex _copyStagingPoolLock;
    NSMutableArray<NVMTLTexture *> *_freeCopyStagingTexs;
    uint64_t _copyStagingLastUsedNs;
    std::deque<std::pair<uint64_t, NVMTLTexture *>> _pendingRecycleTexs;
    uint64_t _pendingRecycleBytes;
    std::atomic<uint32_t> _pendingRecycleCount;
    bool _copyStagingPoolClosed;
    struct NVIOSurfTexCacheEntry {
        IOSurfaceID sid;
        NSUInteger plane;
        size_t bytesPerRow;
        size_t allocSize;
        bool displayable;
        MTLStorageMode storageMode;
        MTLCPUCacheMode cpuCacheMode;
        MTLHazardTrackingMode hazardTrackingMode;
        bool allowGpuOpt;
        uint64_t bytes;
        uint64_t bornNs;
        uint64_t parkedNs;
        NVMTLTexture *tex;
    };
    std::mutex _iosurfCacheLock;
    std::vector<NVIOSurfTexCacheEntry> _iosurfTexCache;
    uint64_t _iosurfCacheBytes;
    uint64_t _iosurfNewSidNs[16];
    uint8_t _iosurfNewSidIdx;
    IOSurfaceID _iosurfRecentSids[64];
    uint8_t _iosurfRecentIdx;
    bool _iosurfCacheSweepScheduled;
    bool _iosurfCacheDropBacklog;
    bool _iosurfCacheClosed;
    dispatch_queue_t _iosurfTeardownQueue;
    BOOL _iosurfCacheDisabled;
    std::mutex _builtinLock;
    std::mutex _renderPsoCacheLock;
    NVMTLRenderPsoCache _renderPsoCache;
    NVMTLShaderCodeSlice _builtinSlices[20];
    NVMTLShaderUpload _recentUploads[256];
    size_t _nextUpload;
    NVAirShaderResult *_builtinIndirectPrepResult;
    NVAirShaderResult *_builtinIcbComputePrepResult;
    NVAirShaderResult *_builtinIcbRenderPrepResult;
    NVAirShaderResult *_builtinBufferCopyResult;
    NVAirShaderResult *_builtinBufferFillResult;
    NVAirShaderResult *_builtinTexCopy2dResult[3];
    NSMutableArray<NVMTLBuffer *> *_persistentSlabs;
    NVMTLBuffer *_activePersistentSlab;
    uint8_t *_persistentCpu;
    uint64_t _persistentGpu;
    size_t _persistentCap;
    size_t _persistentCursor;
    NVMTLCompiler *_compiler;
    id _indirectArgumentBufferDecodingData;
    NSArray<id<MTLCounterSet>> *_counterSets;
    std::atomic<bool> _statisticsCountersEnabled;
    std::atomic<bool> _hasCounterSampleBuffers;
    std::mutex _tsCalibLock;
    BOOL _tsCalibrated;
    uint64_t _tsCpuBaseNs;
    uint64_t _tsGpuBaseNs;
    std::atomic<bool> _dirtyRingReady;
    std::mutex _dirtyRingLock;
    std::atomic<uint32_t> _inFlightCommandBuffers;
    std::mutex _cbSeqLock;
    std::atomic<uint64_t> _cbSubmitSeq;
    std::atomic<uint64_t> _cbRetiredSeq;
    uint64_t _cbSeqHead;
    uint64_t _cbSeqDoneMask;
    std::deque<std::pair<uint64_t, bool>> _inFlightCbSeqs;
    std::mutex _activeResidencyLock;
    NSHashTable<NVMTLResidencySet *> *_activeResidencySets;
    std::atomic<uint32_t> _activeResidencySetCount;
    std::mutex _gpuVaMapLock;
    std::map<uint64_t, NVMTLGpuVaNode *> _gpuVaBufMap;
    std::map<uint64_t, NVMTLGpuVaNode *> _gpuVaHeapMap;
    std::atomic<uint32_t> _createdQueueCount;
    std::atomic<uint32_t> _liveQueueCount;
    std::mutex _bufPoolLock[3];
    NSMutableArray<NVMTLHeap *> *_bufPoolHeaps[3];
    NVMTLPrivatePoolSlab *_activePrivSlab;
    NSMutableArray<NVMTLPrivatePoolSlab *> *_readyPrivSlabs;
    uint32_t _privPoolSlabCount;
    bool _privPoolClosed;
    std::atomic<uint32_t> _privSmallAllocCount;
    dispatch_queue_t _privPoolZeroQueue;
    std::atomic<bool> _idlePoolTrimScheduled;
    BOOL _bufPoolDisabled;
    BOOL _privBufPoolDisabled;
    std::mutex _privTexPoolLock;
    NSMutableArray<NVMTLPrivTexPoolSlab *> *_privTexPoolSlabs;
    struct NVMTLQueuedPrivTexFree {
        uint64_t retireSeq;
        NVMTLPrivTexPoolSlab *slab;
        NSUInteger offset;
        NSUInteger size;
    };
    std::deque<NVMTLQueuedPrivTexFree> _pendingPrivTexFrees;
    std::atomic<uint32_t> _pendingPrivTexFreeCount;
    std::atomic<uint32_t> _privTexAllocCount;
    uint32_t _privTexPoolSlabCount;
    bool _privTexPoolClosed;
    BOOL _privTexPoolDisabled;
}

static void enableAngleMetalOnNvidia(void) {
    const char *opt = getenv("NVMTL_ANGLE_METAL");
    if (opt && (strcmp(opt, "0") == 0 || strcmp(opt, "false") == 0 || strcmp(opt, "FALSE") == 0 ||
                strcmp(opt, "no") == 0 || strcmp(opt, "NO") == 0)) {
        return;
    }
    const char *cur = getenv("ANGLE_FEATURE_OVERRIDES_DISABLED");
    if (cur && strstr(cur, "disableMetalOnNvidia") != nullptr) {
        return;
    }
    if (cur && cur[0] != '\0') {
        std::string next(cur);
        next.push_back(':');
        next.append("disableMetalOnNvidia");
        setenv("ANGLE_FEATURE_OVERRIDES_DISABLED", next.c_str(), 1);
    } else {
        setenv("ANGLE_FEATURE_OVERRIDES_DISABLED", "disableMetalOnNvidia", 1);
    }
}

static const char kNVMTLGlRendererSuffix[] =
    "/AppleMetalOpenGLRenderer.bundle/Contents/MacOS/AppleMetalOpenGLRenderer";
static const char kNVMTLGlNvidiaCapsSym[] = "__ZZN12GLDDeviceRec19initWithDisplayMaskEjE6nvidia";
static const uint8_t kNVMTLGlNvidiaCapsExpected[20] = {
    0x40, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0x80, 0x42, 0, 0, 0x80, 0x41, 0, 0, 0, 0
};
static constexpr uint8_t kNVMTLGlCapProvokingVertex = 0x08u;

static uint8_t *nvmtlFindLocalMachOSymbol(const struct mach_header_64 *mh, const char *name) {
    const struct load_command *lc = reinterpret_cast<const struct load_command *>(mh + 1);
    const struct segment_command_64 *text = nullptr;
    const struct segment_command_64 *linkedit = nullptr;
    const struct symtab_command *st = nullptr;
    for (uint32_t i = 0u; i < mh->ncmds; ++i) {
        if (lc->cmd == LC_SEGMENT_64) {
            const auto *sg = reinterpret_cast<const struct segment_command_64 *>(lc);
            if (strcmp(sg->segname, SEG_TEXT) == 0) {
                text = sg;
            } else if (strcmp(sg->segname, SEG_LINKEDIT) == 0) {
                linkedit = sg;
            }
        } else if (lc->cmd == LC_SYMTAB) {
            st = reinterpret_cast<const struct symtab_command *>(lc);
        }
        lc = reinterpret_cast<const struct load_command *>(reinterpret_cast<const char *>(lc) + lc->cmdsize);
    }
    if (!text || !linkedit || !st) {
        return nullptr;
    }
    const intptr_t slide = reinterpret_cast<intptr_t>(mh) - static_cast<intptr_t>(text->vmaddr);
    const char *base = reinterpret_cast<const char *>(slide + static_cast<intptr_t>(linkedit->vmaddr - linkedit->fileoff));
    const auto *sym = reinterpret_cast<const struct nlist_64 *>(base + st->symoff);
    const char *strs = base + st->stroff;
    for (uint32_t i = 0u; i < st->nsyms; ++i) {
        if ((sym[i].n_type & N_STAB) == 0 && sym[i].n_value != 0u &&
            strcmp(strs + sym[i].n_un.n_strx, name) == 0) {
            return reinterpret_cast<uint8_t *>(static_cast<intptr_t>(sym[i].n_value) + slide);
        }
    }
    return nullptr;
}

static void nvmtlPatchGlProvokingVertexImage(const struct mach_header *mh, intptr_t slide) {
    (void)slide;
    if (!mh || mh->magic != MH_MAGIC_64) {
        return;
    }
    Dl_info info {};
    const char *path = dladdr(mh, &info) ? info.dli_fname : nullptr;
    const size_t n = path ? strlen(path) : 0u;
    const size_t k = sizeof(kNVMTLGlRendererSuffix) - 1u;
    if (n < k || strcmp(path + n - k, kNVMTLGlRendererSuffix) != 0) {
        return;
    }
    uint8_t *caps = nvmtlFindLocalMachOSymbol(reinterpret_cast<const struct mach_header_64 *>(mh), kNVMTLGlNvidiaCapsSym);
    if (!caps || (caps[0] & kNVMTLGlCapProvokingVertex) != 0u) {
        return;
    }
    if (memcmp(caps, kNVMTLGlNvidiaCapsExpected, sizeof(kNVMTLGlNvidiaCapsExpected)) != 0) {
        return;
    }
    const vm_address_t page = reinterpret_cast<vm_address_t>(caps) & ~(static_cast<vm_address_t>(vm_page_size) - 1u);
    if (vm_protect(mach_task_self(), page, vm_page_size, FALSE, VM_PROT_READ | VM_PROT_WRITE | VM_PROT_COPY) != KERN_SUCCESS) {
        return;
    }
    caps[0] |= kNVMTLGlCapProvokingVertex;
    (void)vm_protect(mach_task_self(), page, vm_page_size, FALSE, VM_PROT_READ);
}

static void enableAppleGlProvokingVertexIfLoaded(void) {
    const char *opt = getenv("NVMTL_GL_PROVOKING_VERTEX");
    if (opt && (strcmp(opt, "0") == 0 || strcmp(opt, "false") == 0 || strcmp(opt, "no") == 0)) {
        return;
    }
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        _dyld_register_func_for_add_image(nvmtlPatchGlProvokingVertexImage);
    });
}

extern "C" Class _Nullable gNVMTLBufClass = Nil;
extern "C" Class _Nullable gNVMTLTexClass = Nil;
extern "C" Class _Nullable gNVMTLHeapClass = Nil;
extern "C" Class _Nullable gNVMTLCbClass = Nil;

+ (void)load {
    gNVMTLBufClass = [NVMTLBuffer class];
    gNVMTLTexClass = [NVMTLTexture class];
    gNVMTLHeapClass = [NVMTLHeap class];
    gNVMTLCbClass = [NVMTLCommandBuffer class];
    attachRuntimeMetalProtocols();
    installDebugResidencySetCompatIfLoaded();
    enableAngleMetalOnNvidia();
    enableAppleGlProvokingVertexIfLoaded();
}

- (nullable instancetype)initWithAcceleratorPort:(io_service_t)acceleratorPort {
    self = [super initWithAcceleratorPort:acceleratorPort];
    if (!self) {
        return nil;
    }

    (void)nvmtl_get_abi();

    uint32_t sm = readIORegU32(acceleratorPort, CFSTR("NVSMVersion"), 0u);
    uint32_t chipset = readIORegU32(acceleratorPort, CFSTR("NVChipset"), 0u);
    if (!chipset)
        chipset = (readIORegU32(acceleratorPort, CFSTR("NVPMCBoot0"), 0u) >> 20) & 0x1ffu;
    uint32_t clsGpfifo = readIORegU32(acceleratorPort, CFSTR("NVClassGpfifo"), 0u);
    uint32_t clsEng3D = readIORegU32(acceleratorPort, CFSTR("NVClassEng3D"), 0u);
    uint32_t clsCompute = readIORegU32(acceleratorPort, CFSTR("NVClassCompute"), 0u);
    uint32_t clsCopy = readIORegU32(acceleratorPort, CFSTR("NVClassCopy"), 0u);
    uint32_t tpcCount = readIORegU32(acceleratorPort, CFSTR("NVTPCCount"), 0u);
    uint32_t vramMb = readIORegU32(acceleratorPort, CFSTR("VRAM,totalMB"), 0u);
    std::string chip = readIORegString(acceleratorPort, CFSTR("NVChipName"), "NVIDIA GPU");

    _acceleratorPort = IO_OBJECT_NULL;
    _staticBar1 = false;
    _statusPageBuffer = nil;
    _statusPage = nullptr;
    _ioregResetGenDenied.store(false, std::memory_order_relaxed);
    if (acceleratorPort != IO_OBJECT_NULL) {
        IOObjectRetain(acceleratorPort);
        _acceleratorPort = acceleratorPort;
        _staticBar1 = readIORegU64(acceleratorPort, CFSTR("NVBar1StaticBytes"), 0u) != 0u;
    }
    _bar1WcRingCap = readIORegU64(_acceleratorPort, CFSTR("NVBar1WcRingCap"), 0u);
    _internalBar1Bytes.store(0u, std::memory_order_relaxed);
    _compressionSupported = readIORegBool(_acceleratorPort, CFSTR("NVCompressionSupported"), NO);
    const uint32_t videoDecodeMask = readIORegU32(_acceleratorPort, CFSTR("NVVideoDecodeMask"), 0u);
    nvmtl_webkit_install((videoDecodeMask & 0x8u) != 0u);

    if (!vramMb ||
        sm > UINT8_MAX ||
        chipset > UINT16_MAX ||
        clsGpfifo > UINT16_MAX ||
        clsEng3D > UINT16_MAX ||
        clsCompute > UINT16_MAX ||
        clsCopy > UINT16_MAX ||
        tpcCount > UINT16_MAX)
        return nil;
    const uint64_t vramBytes = static_cast<uint64_t>(vramMb) << 20;
    NVAirDeviceDesc airDesc {};
    airDesc.sm = static_cast<uint8_t>(sm);
    airDesc.chipset = static_cast<uint16_t>(chipset);
    airDesc.cls_gpfifo = static_cast<uint16_t>(clsGpfifo);
    airDesc.cls_eng3d = static_cast<uint16_t>(clsEng3D);
    airDesc.cls_compute = static_cast<uint16_t>(clsCompute);
    airDesc.cls_copy = static_cast<uint16_t>(clsCopy);
    airDesc.tpc_count = static_cast<uint16_t>(tpcCount);
    airDesc.vram_bytes = vramBytes;
    airDesc.disable_tensor_cores = !chipset || !readIORegBool(acceleratorPort, CFSTR("NVHasTensorCores"), NO);
    if (!nvmtl_device_info_from_desc(&airDesc, chip.c_str(), &_hwInfo))
        return nil;

    // Enable clear-only single-pass ZCULL by default when NVZcullInfo is valid (NVMTL_ZCULL=0 disables).
    if (const char *zcEnv = getenv("NVMTL_ZCULL"); !(zcEnv != nullptr && zcEnv[0] == '0') &&
        _acceleratorPort != IO_OBJECT_NULL) {
        CFTypeRef zcVal = copyIORegProperty(_acceleratorPort, CFSTR("NVZcullInfo"));
        if (zcVal) {
            if (CFGetTypeID(zcVal) == CFDataGetTypeID() &&
                CFDataGetLength(static_cast<CFDataRef>(zcVal)) >= static_cast<CFIndex>(10u * sizeof(uint32_t))) {
                uint32_t words[10] {};
                memcpy(words, CFDataGetBytePtr(static_cast<CFDataRef>(zcVal)), sizeof(words));
                if (words[2] > 0u && words[3] > 0u && words[7] >= 1u && words[7] <= 16u &&
                    words[8] > 0u && words[9] > 0u) {
                    memcpy(_hwInfo.zcull_info, words, sizeof(words));
                    _hwInfo.zcull_info[10] = 0u;
                    _hwInfo.zcull_info[11] = 0u;
                    _hwInfo.has_zcull_info = true;
                }
            }
            CFRelease(zcVal);
        }
    }

    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarSegmentByteThreshold >= 0) {
        // MTLIOAccelDevice::lazyInitialize zeroes _segmentByteThreshold; set a real working-set
        // budget so IOAccelResourceListAddResource never underflows remainingBytes.
        uint64_t threshold = vramBytes;
        constexpr uint64_t kMinSegmentThreshold = 1024ull * 1024ull * 1024ull;
        if (threshold < kMinSegmentThreshold) {
            threshold = kMinSegmentThreshold;
        }
        uint8_t *raw = reinterpret_cast<uint8_t *>((__bridge void *)self);
        *reinterpret_cast<uint64_t *>(raw + abi->ivarSegmentByteThreshold) = threshold;
    }

    _deviceName = [NSString stringWithUTF8String:_hwInfo.chip_name];
    _familyName = [NSString stringWithFormat:@"GeForce %s", nv_gpu_profile(_hwInfo.sm)->family];
    _metalAssertionsEnabled = NO;
    if ([self respondsToSelector:@selector(setDeviceProfile:)]) {
        // Profile 10002 advertises Mac2 + Metal3 feature support in Metal.framework.
        [self setDeviceProfile:10002u];
    }
    // Populate _MTLDevice::_limits, GPU family bitmasks, and feature queries from the profile.
    for (const char *selName : {"initLimits", "initGPUFamilySupport", "initFeatureQueries", "initWorkarounds"}) {
        SEL initSel = sel_registerName(selName);
        if ([self respondsToSelector:initSel]) {
            reinterpret_cast<void (*)(id, SEL)>(objc_msgSend)(self, initSel);
        }
    }

    Class archCls = objc_lookUpClass("MTLArchitecture");
    if (archCls) {
        id archObj = nil;
        SEL initRevSel = sel_registerName("initWithCPUType:cpuSubtype:revision:");
        if ([archCls instancesRespondToSelector:initRevSel]) {
            archObj = reinterpret_cast<id (*)(id, SEL, int, int, NSString *)>(objc_msgSend)(
                [archCls alloc], initRevSel, 0x100004E, static_cast<int>(_hwInfo.sm), @"");
        } else {
            archObj = [[archCls alloc] init];
        }
        if (archObj) {
            _architectureName = [[NSString alloc] initWithFormat:@"nvidia_sm%u", _hwInfo.sm];
            Ivar nameIv = class_getInstanceVariable(archCls, "_name");
            if (nameIv) {
                // MTLArchitecture is MRC so object_setIvar does not retain; pass a +1 retained copy
                // matching -[MTLArchitecture dealloc]'s release and keep _architectureName alive.
                object_setIvar(archObj, nameIv, (__bridge id)CFRetain((__bridge CFTypeRef)_architectureName));
            }
            _architecture = archObj;
        }
    }

    Class tdaCls = objc_lookUpClass("MTLTargetDeviceArchitecture");
    if (tdaCls) {
        id tda = [[tdaCls alloc] init];
        if (tda) {
            reinterpret_cast<void (*)(id, SEL, uint32_t)>(objc_msgSend)(
                tda, sel_registerName("setCpuType:"), 0x100004Eu);
            reinterpret_cast<void (*)(id, SEL, uint32_t)>(objc_msgSend)(
                tda, sel_registerName("setSubType:"), static_cast<uint32_t>(_hwInfo.sm));
            struct {
                uint16_t major;
                uint8_t minor;
                uint8_t update;
            } ver {1u, 0u, 0u};
            reinterpret_cast<void (*)(id, SEL, decltype(ver))>(objc_msgSend)(tda, sel_registerName("setVersion:"), ver);
            reinterpret_cast<void (*)(id, SEL, uint64_t)>(objc_msgSend)(
                tda, sel_registerName("setDriverVersion:"), 1ull);
            _targetDeviceArchitecture = tda;
        }
    }

    _airCompiler = nvair_compiler_create_for_device(&airDesc);
    if (!_airCompiler) {
        return nil;
    }
    _cachedQmdBytes = nvair_qmd_size(_airCompiler);
    _compiler = [[NVMTLCompiler alloc] initWithDevice:self];

    // Skip disk shader cache creation for system daemons rooted at /var/empty (e.g. WindowServer)
    // and avoid triggering macOS sandbox violations when ~/Library/Caches is read-only.
    NSString *homeDir = NSHomeDirectory();
    if (homeDir && ![homeDir hasPrefix:@"/var/empty"] && ![homeDir hasPrefix:@"/private/var/empty"]) {
        NSFileManager *fm = [NSFileManager defaultManager];
        NSString *cachesDir = nil;
        NSArray<NSString *> *paths = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
        if (paths.count > 0 && [fm isWritableFileAtPath:paths[0]]) {
            cachesDir = [paths[0] stringByAppendingPathComponent:@"com.lzhoang2801.NVMTLDriver"];
        } else {
            NSString *tmpBase = NSTemporaryDirectory();
            if (tmpBase && [fm isWritableFileAtPath:tmpBase]) {
                cachesDir = [tmpBase stringByAppendingPathComponent:@"com.lzhoang2801.NVMTLDriver"];
            }
        }
        if (cachesDir) {
            BOOL isDir = NO;
            if (([fm fileExistsAtPath:cachesDir isDirectory:&isDir] && isDir) ||
                [fm createDirectoryAtPath:cachesDir withIntermediateDirectories:YES attributes:nil error:nil]) {
                if ([fm isWritableFileAtPath:cachesDir]) {
                    _cacheDir = cachesDir.UTF8String;
                }
            }
        }
    }

    // Defer descriptor pool allocation until first GPU resource/queue use so
    // GPU-enumerating background processes hold zero BAR1/VRAM budget.
    _descPoolReady.store(false, std::memory_order_relaxed);
    _descriptorBuffer = nil;
    _descriptorCpu = nullptr;
    _descriptorGpu = 0u;
    _nextTicSlot = 1u;
    _nextTscSlot = 1u;
    _linearClampTscSlot = 0u;

    _shaderSlabs = [[NSMutableArray alloc] initWithCapacity:4];
    _activeShaderSlab = nil;
    _activeShaderCpu = nullptr;
    _activeShaderGpu = 0u;
    _activeShaderCap = 0u;
    _shaderCursor = 0u;
    _activeShaderIsPrivate = NO;
    _shaderUploadQueue = nil;
    _surfaceSyncQueue = nil;
    _pendingRecycleBytes = 0u;
    _pendingRecycleCount.store(0u, std::memory_order_relaxed);
    _copyStagingPoolClosed = false;
    _iosurfCacheBytes = 0u;
    memset(_iosurfNewSidNs, 0, sizeof(_iosurfNewSidNs));
    _iosurfNewSidIdx = 0u;
    memset(_iosurfRecentSids, 0, sizeof(_iosurfRecentSids));
    _iosurfRecentIdx = 0u;
    _iosurfCacheSweepScheduled = false;
    _iosurfCacheDropBacklog = false;
    _iosurfCacheClosed = false;
    {
        dispatch_queue_attr_t tdAttr =
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
        _iosurfTeardownQueue = dispatch_queue_create("com.lzhoang2801.nvmtl.iosurfTeardown", tdAttr);
    }
    {
        const char *noIos = getenv("NVMTL_IOSURF_CACHE");
        _iosurfCacheDisabled = (noIos && strcmp(noIos, "0") == 0);
    }
    _inFlightCommandBuffers.store(0u, std::memory_order_relaxed);
    _cbSubmitSeq.store(0u, std::memory_order_relaxed);
    _cbRetiredSeq.store(0u, std::memory_order_relaxed);
    _cbSeqHead = 1u;
    _cbSeqDoneMask = 0u;
    _fenceSemBuffer = nil;
    _fenceSemCpu = nullptr;
    _fenceSemGpu = 0u;
    _nextFenceSemSlot = 0u;
    dispatch_queue_attr_t compileAttr =
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INITIATED, 0);
    _pipelineCompileQueue = dispatch_queue_create("com.lzhoang2801.nvmtl.pipelineCompile", compileAttr);
    _shaderSlabGeneration.store(0u, std::memory_order_relaxed);
    _ticPoolGeneration.store(1u, std::memory_order_relaxed);
    _tscPoolGeneration.store(1u, std::memory_order_relaxed);
    _freeTransientSlabs = [[NSMutableArray alloc] initWithCapacity:16];
    _freeTransientBytes = 0u;
    _freeBar1TransientBytes = 0u;
    _transientLastUsedNs = 0u;
    NVMTLTensorGemmEnsureInstalled();
    _freeReadbackStages = [[NSMutableArray alloc] initWithCapacity:2];
    _freeCopyStagingTexs = [[NSMutableArray alloc] initWithCapacity:12];
    _copyStagingLastUsedNs = 0u;
    memset(_builtinSlices, 0, sizeof(_builtinSlices));
    _builtinIndirectPrepResult = nullptr;
    _builtinIcbComputePrepResult = nullptr;
    _builtinIcbRenderPrepResult = nullptr;
    _builtinBufferCopyResult = nullptr;
    _builtinBufferFillResult = nullptr;
    _builtinTexCopy2dResult[0] = nullptr;
    _builtinTexCopy2dResult[1] = nullptr;
    _builtinTexCopy2dResult[2] = nullptr;
    _dirtyRingReady.store(false, std::memory_order_relaxed);
    _activeResidencySets = [NSHashTable weakObjectsHashTable];
    _activeResidencySetCount.store(0u, std::memory_order_relaxed);
    _createdQueueCount.store(0u, std::memory_order_relaxed);
    _liveQueueCount.store(0u, std::memory_order_relaxed);
    for (int i = 0; i < 3; ++i) {
        _bufPoolHeaps[i] = [[NSMutableArray alloc] initWithCapacity:4];
    }
    _activePrivSlab = nil;
    _readyPrivSlabs = [[NSMutableArray alloc] initWithCapacity:4];
    _privPoolSlabCount = 0u;
    _privPoolClosed = false;
    _privSmallAllocCount.store(0u, std::memory_order_relaxed);
    _idlePoolTrimScheduled.store(false, std::memory_order_relaxed);
    dispatch_queue_attr_t zeroAttr =
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
    _privPoolZeroQueue = dispatch_queue_create("com.lzhoang2801.nvmtl.privPoolZero", zeroAttr);
    {
        const char *noPool = getenv("NVMTL_NO_BUFPOOL");
        _bufPoolDisabled = (noPool && strcmp(noPool, "1") == 0);
        const char *noPrivPool = getenv("NVMTL_NO_PRIV_BUFPOOL");
        _privBufPoolDisabled = _bufPoolDisabled || (noPrivPool && strcmp(noPrivPool, "1") == 0);
    }
    _privTexPoolSlabs = [[NSMutableArray alloc] initWithCapacity:4];
    _pendingPrivTexFreeCount.store(0u, std::memory_order_relaxed);
    _privTexAllocCount.store(0u, std::memory_order_relaxed);
    _privTexPoolSlabCount = 0u;
    _privTexPoolClosed = false;
    {
        const char *noPrivTex = getenv("NVMTL_PRIV_TEX_POOL");
        _privTexPoolDisabled = (noPrivTex && strcmp(noPrivTex, "0") == 0);
    }
    installDebugResidencySetCompatIfLoaded();

    NVMTLBuffer *statusBuf = [[NVMTLBuffer alloc] initStatusPageWithDevice:self];
    if (statusBuf && statusBuf.statusPagePtr != nullptr) {
        _statusPageBuffer = statusBuf;
        _statusPage = statusBuf.statusPagePtr;
    }
    nvmtl_windowserver_configure_backdrop_scale();
    return self;
}

static IOAccelResourceRef resolveDeviceResourceRef(MTLIOAccelResource *res) {
    if (!res) {
        return nullptr;
    }
    if ([res respondsToSelector:@selector(resourceRef)]) {
        IOAccelResourceRef ref = [res resourceRef];
        if (ref) {
            return ref;
        }
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarResourceRes >= 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>((__bridge const void *)res);
        return *reinterpret_cast<const IOAccelResourceRef *>(raw + abi->ivarResourceRes + kNVMTLResourcePrivateRefOff);
    }
    return nullptr;
}

- (BOOL)ensureDirtyRingReady {
    if (_dirtyRingReady.load(std::memory_order_acquire)) {
        return YES;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (!abi->sharedSetupDirtyRing || !abi->resourceDirtyBufferRange) {
        return NO;
    }
    std::lock_guard<std::mutex> lock(_dirtyRingLock);
    if (_dirtyRingReady.load(std::memory_order_relaxed)) {
        return YES;
    }
    IOAccelSharedRef sr = nullptr;
    if ([self respondsToSelector:@selector(sharedRef)]) {
        sr = [self sharedRef];
    }
    if (!sr && abi->ivarSharedRef >= 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>((__bridge const void *)self);
        sr = *reinterpret_cast<const IOAccelSharedRef *>(raw + abi->ivarSharedRef);
    }
    if (!sr) {
        return NO;
    }
    abi->sharedSetupDirtyRing(sr);
    const auto *srRaw = reinterpret_cast<const uint8_t *>(sr);
    const uint64_t readPtrVa = *reinterpret_cast<const uint64_t *>(srRaw + 0x38u);
    const uint64_t writePtrVa = *reinterpret_cast<const uint64_t *>(srRaw + 0x40u);
    if (readPtrVa == 0u || writePtrVa == 0u) {
        return NO;
    }
    _dirtyRingReady.store(true, std::memory_order_release);
    return YES;
}

- (void)notifyDirtyBufferRangeForResource:(MTLIOAccelResource *)resource
                                   offset:(uint64_t)offset
                                   length:(uint64_t)length {
    if (!resource || length == 0u || ![self ensureDirtyRingReady]) {
        return;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    IOAccelResourceRef resRef = resolveDeviceResourceRef(resource);
    if (!resRef || !abi->resourceDirtyBufferRange) {
        return;
    }
    std::lock_guard<std::mutex> lock(_dirtyRingLock);
    (void)abi->resourceDirtyBufferRange(resRef, offset, length);
}

- (void)notifyDirtyFaceLevelsForResource:(MTLIOAccelResource *)resource
                                    face:(uint32_t)face
                               levelMask:(uint32_t)levelMask {
    if (!resource || levelMask == 0u || ![self ensureDirtyRingReady]) {
        return;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    IOAccelResourceRef resRef = resolveDeviceResourceRef(resource);
    if (!resRef || !abi->resourceDirtyFaceLevels) {
        return;
    }
    std::lock_guard<std::mutex> lock(_dirtyRingLock);
    (void)abi->resourceDirtyFaceLevels(resRef, face, levelMask);
}

- (void)notifyDirtyVendorCommandForResource:(MTLIOAccelResource *)resource
                                     opcode:(uint32_t)opcode
                                    payload:(uint64_t)payload {
    if (!resource || opcode < 0xFFu || ![self ensureDirtyRingReady]) {
        return;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    IOAccelResourceRef resRef = resolveDeviceResourceRef(resource);
    if (!resRef || !abi->resourceDirtyVendorCommand) {
        return;
    }
    std::lock_guard<std::mutex> lock(_dirtyRingLock);
    (void)abi->resourceDirtyVendorCommand(resRef, opcode, payload);
}

- (void)dealloc {
    {
        std::vector<NVMTLRenderPsoCacheEntry> droppedPsos;
        {
            std::lock_guard<std::mutex> lock(_renderPsoCacheLock);
            _renderPsoCache.takeAll(droppedPsos);
        }
    }
    {
        std::lock_guard<std::mutex> lock(_gpuVaMapLock);
        for (auto &kv : _gpuVaBufMap) {
            NVMTLGpuVaNode *cur = kv.second;
            while (cur) {
                NVMTLGpuVaNode *nxt = cur->next;
                delete cur;
                cur = nxt;
            }
        }
        _gpuVaBufMap.clear();
        for (auto &kv : _gpuVaHeapMap) {
            NVMTLGpuVaNode *cur = kv.second;
            while (cur) {
                NVMTLGpuVaNode *nxt = cur->next;
                delete cur;
                cur = nxt;
            }
        }
        _gpuVaHeapMap.clear();
    }
    {
        NVMTLPrivatePoolSlab *goneActive = nil;
        NSMutableArray<NVMTLPrivatePoolSlab *> *goneReady = nil;
        {
            std::lock_guard<std::mutex> lock(_bufPoolLock[2]);
            _privPoolClosed = true;
            goneActive = _activePrivSlab;
            _activePrivSlab = nil;
            goneReady = _readyPrivSlabs;
            _readyPrivSlabs = nil;
            _privPoolSlabCount = 0u;
        }
        goneActive = nil;
        [goneReady removeAllObjects];
    }
    {
        std::deque<std::pair<uint64_t, NVMTLTexture *>> goneTexs;
        {
            std::lock_guard<std::mutex> lock(_copyStagingPoolLock);
            _copyStagingPoolClosed = true;
            goneTexs.swap(_pendingRecycleTexs);
            _pendingRecycleBytes = 0u;
            _pendingRecycleCount.store(0u, std::memory_order_relaxed);
        }
    }
    {
        std::deque<NVMTLQueuedPrivTexFree> gonePtFrees;
        NSMutableArray<NVMTLPrivTexPoolSlab *> *gonePtSlabs = nil;
        {
            std::lock_guard<std::mutex> lock(_privTexPoolLock);
            _privTexPoolClosed = true;
            gonePtFrees.swap(_pendingPrivTexFrees);
            _pendingPrivTexFreeCount.store(0u, std::memory_order_relaxed);
            gonePtSlabs = _privTexPoolSlabs;
            _privTexPoolSlabs = nil;
            _privTexPoolSlabCount = 0u;
        }
        gonePtFrees.clear();
        [gonePtSlabs removeAllObjects];
    }
    {
        std::vector<NVIOSurfTexCacheEntry> gone;
        {
            std::lock_guard<std::mutex> lock(_iosurfCacheLock);
            _iosurfCacheClosed = true;
            gone.swap(_iosurfTexCache);
            _iosurfCacheBytes = 0u;
        }
    }
    _nvConvContextPtr.store(nullptr, std::memory_order_release);
    _nvConvContext = nil;
    _iosurfTeardownQueue = nil;
    _statusPage = nullptr;
    _statusPageBuffer = nil;
    _shaderUploadQueue = nil;
    _surfaceSyncQueue = nil;
    if (_builtinIndirectPrepResult) {
        nvair_result_destroy(_builtinIndirectPrepResult);
        _builtinIndirectPrepResult = nullptr;
    }
    if (_builtinIcbComputePrepResult) {
        nvair_result_destroy(_builtinIcbComputePrepResult);
        _builtinIcbComputePrepResult = nullptr;
    }
    if (_builtinIcbRenderPrepResult) {
        nvair_result_destroy(_builtinIcbRenderPrepResult);
        _builtinIcbRenderPrepResult = nullptr;
    }
    if (_builtinBufferCopyResult) {
        nvair_result_destroy(_builtinBufferCopyResult);
        _builtinBufferCopyResult = nullptr;
    }
    if (_builtinBufferFillResult) {
        nvair_result_destroy(_builtinBufferFillResult);
        _builtinBufferFillResult = nullptr;
    }
    for (uint32_t i = 0u; i < 3u; ++i) {
        if (_builtinTexCopy2dResult[i]) {
            nvair_result_destroy(_builtinTexCopy2dResult[i]);
            _builtinTexCopy2dResult[i] = nullptr;
        }
    }
    if (_airCompiler) {
        nvair_compiler_destroy(_airCompiler);
        _airCompiler = nullptr;
    }
    if (_acceleratorPort != IO_OBJECT_NULL) {
        IOObjectRelease(_acceleratorPort);
        _acceleratorPort = IO_OBJECT_NULL;
    }
}

- (BOOL)ensureDescriptorPoolLocked {
    if (_descPoolReady.load(std::memory_order_acquire)) {
        return YES;
    }

    // The table is read by every shader queue. Charge it to the same bounded aperture as transient uploads.
    NVMTLBuffer *buffer = [[NVMTLBuffer alloc] initBar1VramWithDevice:self length:kDescPoolBytes];
    if (!buffer) {
        buffer = [[NVMTLBuffer alloc] initWithDevice:self
                                              length:kDescPoolBytes
                                             options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined
                                               bytes:nullptr
                                              noCopy:NO
                                         deallocator:nil];
    }
    if (!buffer.contents || !buffer.gpuAddress) {
        return NO;
    }
    _descriptorBuffer = buffer;
    _descriptorCpu = static_cast<uint8_t *>(buffer.contents);
    _descriptorGpu = buffer.gpuAddress;
    memset(_descriptorCpu, 0, kDescPoolBytes);

    // Reserve slot 0 for null TIC and default nearest-clamp TSC.
    NVMTLTicDesc nullTic {};
    nvmtl_null_pack_tic(&_hwInfo, _descriptorGpu + kZeroPageOffset, &nullTic);
    memcpy(_descriptorCpu + kTicPoolOffset, &nullTic, sizeof(nullTic));
    _nextTicSlot = 1u;

    NVMTLSamplerDesc defaultSamp {};
    defaultSamp.addr_u = NVMTL_ADDR_CLAMP_TO_EDGE;
    defaultSamp.addr_v = NVMTL_ADDR_CLAMP_TO_EDGE;
    defaultSamp.addr_w = NVMTL_ADDR_CLAMP_TO_EDGE;
    defaultSamp.mag_filter = NVMTL_FILTER_NEAREST;
    defaultSamp.min_filter = NVMTL_FILTER_NEAREST;
    defaultSamp.mip_filter = NVMTL_MIP_FILTER_NONE;
    defaultSamp.max_anisotropy = 1u;
    defaultSamp.normalized_coords = true;
    NVMTLTscDesc defaultTsc {};
    nvmtl_sampler_pack_tsc(&_hwInfo, &defaultSamp, &defaultTsc);
    memcpy(_descriptorCpu + kTscPoolOffset, &defaultTsc, sizeof(defaultTsc));
    _nextTscSlot = 1u;

    NVMTLSamplerDesc linearSamp = defaultSamp;
    linearSamp.mag_filter = NVMTL_FILTER_LINEAR;
    linearSamp.min_filter = NVMTL_FILTER_LINEAR;
    NVMTLTscDesc linearTsc {};
    nvmtl_sampler_pack_tsc(&_hwInfo, &linearSamp, &linearTsc);
    _linearClampTscSlot = [self allocTscSlotLocked:&linearTsc];

    // Pre-bake immutable channel-init pushbuffers inside _descriptorBuffer so per-CB prologues
    // only need a tiny transient slice even if a reset or compute->graphics switch occurs before submit.
    _gfxInitDwords = 0u;
    _compInitDwords = 0u;
    {
        NVMTLPushBuf pb {};
        nvmtl_push_init(&pb,
                        reinterpret_cast<uint32_t *>(_descriptorCpu + kGfxInitSliceOffset),
                        kChannelInitSliceBytes / sizeof(uint32_t),
                        _descriptorGpu + kGfxInitSliceOffset);
        if (nvmtl_emit_channel_init(&_hwInfo,
                                    &pb,
                                    _descriptorGpu + kTicPoolOffset,
                                    kTicPoolCapacity,
                                    _descriptorGpu + kTscPoolOffset,
                                    kTscPoolCapacity,
                                    _descriptorGpu + kZeroPageOffset,
                                    _descriptorGpu + kDrawCb0Offset,
                                    0u,
                                    0u) &&
            !pb.overflowed) {
            _gfxInitDwords = static_cast<uint32_t>(nvmtl_push_dwords(&pb));
        }
    }
    if (_hwInfo.cls_compute != 0u) {
        NVMTLPushBuf pb {};
        nvmtl_push_init(&pb,
                        reinterpret_cast<uint32_t *>(_descriptorCpu + kCompInitSliceOffset),
                        kChannelInitSliceBytes / sizeof(uint32_t),
                        _descriptorGpu + kCompInitSliceOffset);
        if (nvmtl_emit_compute_channel_init(&_hwInfo,
                                            &pb,
                                            _descriptorGpu + kTicPoolOffset,
                                            kTicPoolCapacity,
                                            _descriptorGpu + kTscPoolOffset,
                                            kTscPoolCapacity,
                                            0u,
                                            0u) &&
            !pb.overflowed) {
            _compInitDwords = static_cast<uint32_t>(nvmtl_push_dwords(&pb));
        }
    }
#if defined(__x86_64__)
    __builtin_ia32_sfence();
#endif

    _descPoolReady.store(true, std::memory_order_release);
    return YES;
}

- (BOOL)ensureDescriptorPool {
    if (_descPoolReady.load(std::memory_order_acquire)) {
        return YES;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    return [self ensureDescriptorPoolLocked];
}

- (const NVMTLDeviceInfo *)hwInfo {
    return &_hwInfo;
}
- (NVAirCompiler *)airCompiler {
    return _airCompiler;
}
- (uint32_t)qmdSizeBytes {
    return _cachedQmdBytes;
}
- (const char *)shaderCacheDir {
    return _cacheDir.empty() ? nullptr : _cacheDir.c_str();
}
- (uint64_t)ticPoolGpuVa {
    [self ensureDescriptorPool];
    return _descriptorGpu ? (_descriptorGpu + kTicPoolOffset) : 0u;
}
- (uint32_t)ticPoolCapacity {
    return kTicPoolCapacity;
}
- (uint64_t)tscPoolGpuVa {
    [self ensureDescriptorPool];
    return _descriptorGpu ? (_descriptorGpu + kTscPoolOffset) : 0u;
}
- (uint32_t)tscPoolCapacity {
    return kTscPoolCapacity;
}
- (uint64_t)zeroPageGpuVa {
    [self ensureDescriptorPool];
    return _descriptorGpu ? (_descriptorGpu + kZeroPageOffset) : 0u;
}
- (uint64_t)drawCb0GpuVa {
    [self ensureDescriptorPool];
    return _descriptorGpu ? (_descriptorGpu + kDrawCb0Offset) : 0u;
}
- (uint64_t)shaderSlabGeneration {
    return _shaderSlabGeneration.load(std::memory_order_acquire);
}
- (uint64_t)ticPoolGeneration {
    return _ticPoolGeneration.load(std::memory_order_acquire);
}
- (uint64_t)tscPoolGeneration {
    return _tscPoolGeneration.load(std::memory_order_acquire);
}
- (uint64_t)channelResetGeneration {
    if (_statusPage != nullptr) {
        return __atomic_load_n(&_statusPage->channelResetGen, __ATOMIC_ACQUIRE);
    }
    return 0u;
}
- (uint64_t)liveChannelResetGeneration {
    if (_statusPage != nullptr) {
        return __atomic_load_n(&_statusPage->channelResetGen, __ATOMIC_ACQUIRE);
    }
    if (_acceleratorPort == IO_OBJECT_NULL || _ioregResetGenDenied.load(std::memory_order_relaxed)) {
        return 0u;
    }
    CFTypeRef prop = copyIORegProperty(_acceleratorPort, CFSTR("NVChannelResetGen"));
    if (!prop) {
        // Sandboxed processes without NVCLASS access latch denial on the first miss.
        _ioregResetGenDenied.store(true, std::memory_order_relaxed);
        return 0u;
    }
    uint32_t val = 0u;
    if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
        CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberSInt32Type, &val);
    }
    CFRelease(prop);
    return val;
}
- (uint64_t)bar1WcRingCap {
    return _bar1WcRingCap;
}
- (BOOL)compressionSupported {
    return _compressionSupported;
}
- (void *)nvConvContextPtr {
    return _nvConvContextPtr.load(std::memory_order_acquire);
}
- (void)setNvConvContext:(nullable id)ctx {
    _nvConvContext = ctx;
    _nvConvContextPtr.store((__bridge void *)ctx, std::memory_order_release);
}
- (BOOL)reserveBar1Bytes:(uint64_t)bytes {
    auto &counter = _internalBar1Bytes;
    const uint64_t limit = std::min<uint64_t>(_bar1WcRingCap / 8u, kTransientPoolMaxBytes);
    uint64_t used = counter.load(std::memory_order_relaxed);
    while (used <= limit && bytes <= limit - used) {
        if (counter.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

- (void)releaseBar1Bytes:(uint64_t)bytes {
    _internalBar1Bytes.fetch_sub(bytes, std::memory_order_relaxed);
}

- (uint32_t)linearClampTscSlot {
    [self ensureDescriptorPool];
    return _linearClampTscSlot;
}
- (nullable NVMTLBuffer *)descriptorBuffer {
    return [self ensureDescriptorPool] ? _descriptorBuffer : nil;
}
- (BOOL)hasPrebakedChannelInit {
    return _descPoolReady.load(std::memory_order_acquire) && _gfxInitDwords > 0u &&
           (_hwInfo.cls_compute == 0u || _compInitDwords > 0u);
}
- (uint64_t)gfxInitGpuVa {
    return _gfxInitDwords > 0u ? (_descriptorGpu + kGfxInitSliceOffset) : 0ull;
}
- (uint32_t)gfxInitDwords {
    return _gfxInitDwords;
}
- (uint64_t)compInitGpuVa {
    return _compInitDwords > 0u ? (_descriptorGpu + kCompInitSliceOffset) : 0ull;
}
- (uint32_t)compInitDwords {
    return _compInitDwords;
}

- (uint32_t)allocTicSlotWithDescriptor:(const NVMTLTicDesc *)tic {
    if (!tic) {
        return 0u;
    }
    std::unique_lock<std::mutex> lock(_poolLock);
    if (![self ensureDescriptorPoolLocked] || !_descriptorCpu) {
        return 0u;
    }
    uint32_t slot = 0u;
    const uint64_t retired = _cbRetiredSeq.load(std::memory_order_acquire);
    if (!_freeTicSlots.empty() && _freeTicSlots.front().first <= retired) {
        slot = _freeTicSlots.front().second;
        _freeTicSlots.pop_front();
    } else if (_nextTicSlot < kTicPoolCapacity) {
        slot = _nextTicSlot++;
    } else if (!_freeTicSlots.empty()) {
        // Pool exhausted: wait for the oldest recycled TIC slot's submitting CB to retire instead of
        // overwriting a descriptor currently referenced by encoding or in-flight GPU work (prevents XID 31).
        for (uint32_t waitIter = 0u; waitIter < 5000u; ++waitIter) {
            const uint64_t curRetired = _cbRetiredSeq.load(std::memory_order_acquire);
            if (_freeTicSlots.empty() || _freeTicSlots.front().first <= curRetired) {
                break;
            }
            lock.unlock();
            usleep(100u);
            lock.lock();
        }
        if (!_freeTicSlots.empty() && _freeTicSlots.front().first <= _cbRetiredSeq.load(std::memory_order_acquire)) {
            slot = _freeTicSlots.front().second;
            _freeTicSlots.pop_front();
        } else {
            return 0u;
        }
    } else {
        return 0u;
    }
    const uint32_t off = static_cast<uint32_t>(kTicPoolOffset) + slot * NVMTL_TIC_SIZE;
    memcpy(_descriptorCpu + off, tic, sizeof(*tic));
    publishDescriptor(_ticPoolGeneration);
    return slot;
}

- (void)updateTicSlot:(uint32_t)slot descriptor:(const NVMTLTicDesc *)tic {
    if (!tic || slot == 0u || slot >= kTicPoolCapacity) {
        return;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    if (![self ensureDescriptorPoolLocked] || !_descriptorCpu) {
        return;
    }
    const uint32_t off = static_cast<uint32_t>(kTicPoolOffset) + slot * NVMTL_TIC_SIZE;
    memcpy(_descriptorCpu + off, tic, sizeof(*tic));
    publishDescriptor(_ticPoolGeneration);
}

- (void)freeTicSlot:(uint32_t)slot {
    if (slot == 0u || slot >= kTicPoolCapacity) {
        return;
    }
    // Always fence slot reclamation behind all currently submitted CBs (+2 for any uncommitted CB still encoding);
    // never reclaim early on _inFlightCommandBuffers == 0 because CB #0 may still be encoding references to it.
    const uint64_t retireSeq = _cbSubmitSeq.load(std::memory_order_acquire) + 2u;
    std::lock_guard<std::mutex> lock(_poolLock);
    _ticSlotTextures.erase(slot);
    _freeTicSlots.emplace_back(retireSeq, slot);
}

- (void)registerTexture:(NVMTLTexture *)texture forTicSlot:(uint32_t)slot {
    if (!texture || slot == 0u || slot >= kTicPoolCapacity) {
        return;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    _ticSlotTextures[slot] = texture;
}

- (void)unregisterTexture:(NVMTLTexture *)texture forTicSlot:(uint32_t)slot {
    if (slot == 0u || slot >= kTicPoolCapacity) {
        return;
    }
    NVMTLDeferredObjRelease deferredRelease;
    std::lock_guard<std::mutex> lock(_poolLock);
    auto it = _ticSlotTextures.find(slot);
    if (it != _ticSlotTextures.end()) {
        NVMTLTexture *cur = it->second;
        if (!cur || cur == texture) {
            if (cur) {
                deferredRelease.push(cur);
            }
            _ticSlotTextures.erase(it);
        } else {
            deferredRelease.push(cur);
        }
    }
}

- (nullable NVMTLTexture *)resolveTextureForTicHandle:(uint32_t)ticHandle {
    const uint32_t slot = ticHandle & 0xFFFFFu;
    if (slot == 0u || slot >= kTicPoolCapacity) {
        return nil;
    }
    NVMTLTexture *found = nil;
    {
        std::lock_guard<std::mutex> lock(_poolLock);
        auto it = _ticSlotTextures.find(slot);
        if (it != _ticSlotTextures.end()) {
            found = it->second;
            if (!found) {
                _ticSlotTextures.erase(it);
            }
        }
    }
    return found;
}

- (uint32_t)allocTscSlotLocked:(const NVMTLTscDesc *)tsc {
    if (!tsc || !_descriptorCpu) {
        return 0u;
    }
    const uint64_t retired = _cbRetiredSeq.load(std::memory_order_acquire);
    uint32_t slot = 0u;
    if (!_freeTscSlots.empty() && _freeTscSlots.front().first <= retired) {
        slot = _freeTscSlots.front().second;
        _freeTscSlots.pop_front();
    } else if (_nextTscSlot < kTscPoolCapacity) {
        slot = _nextTscSlot++;
    } else if (!_freeTscSlots.empty()) {
        for (uint32_t waitIter = 0u; waitIter < 5000u; ++waitIter) {
            if (_freeTscSlots.empty() ||
                _freeTscSlots.front().first <= _cbRetiredSeq.load(std::memory_order_acquire)) {
                break;
            }
            _poolLock.unlock();
            usleep(100u);
            _poolLock.lock();
        }
        if (!_freeTscSlots.empty() && _freeTscSlots.front().first <= _cbRetiredSeq.load(std::memory_order_acquire)) {
            slot = _freeTscSlots.front().second;
            _freeTscSlots.pop_front();
        } else {
            return 0u;
        }
    } else {
        return 0u;
    }
    const uint32_t off = static_cast<uint32_t>(kTscPoolOffset) + slot * NVMTL_TSC_SIZE;
    memcpy(_descriptorCpu + off, tsc, sizeof(*tsc));
    publishDescriptor(_tscPoolGeneration);
    return slot;
}

- (uint32_t)allocTscSlotWithDescriptor:(const NVMTLTscDesc *)tsc {
    if (!tsc) {
        return 0u;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    if (![self ensureDescriptorPoolLocked]) {
        return 0u;
    }
    return [self allocTscSlotLocked:tsc];
}

- (void)freeTscSlot:(uint32_t)slot {
    if (slot == 0u || slot >= kTscPoolCapacity) {
        return;
    }
    const uint64_t retireSeq = _cbSubmitSeq.load(std::memory_order_acquire) + 2u;
    std::lock_guard<std::mutex> lock(_poolLock);
    _freeTscSlots.emplace_back(retireSeq, slot);
}

static NVMTLAddressMode mapAirInlineAddressMode(uint8_t mode, uint8_t borderColor) {
    switch (mode) {
    case 0u:
        return (borderColor != 0u) ? NVMTL_ADDR_CLAMP_TO_BORDER : NVMTL_ADDR_CLAMP_TO_ZERO;
    case 1u:
        return NVMTL_ADDR_CLAMP_TO_EDGE;
    case 2u:
        return NVMTL_ADDR_REPEAT;
    case 3u:
        return NVMTL_ADDR_MIRROR_REPEAT;
    case 4u:
        return NVMTL_ADDR_CLAMP_TO_BORDER;
    default:
        return NVMTL_ADDR_CLAMP_TO_EDGE;
    }
}

static NVMTLCompareFunc mapAirInlineCompareFunc(uint8_t cmp) {
    // Apple AIR @__air_sampler_state bits[19:16]:
    //   0=none, 1=less, 2=less_equal, 3=greater, 4=greater_equal, 5=equal, 6=not_equal, 7=always, 8=never
    switch (cmp) {
    case 1u:
        return NVMTL_CMP_LESS;
    case 2u:
        return NVMTL_CMP_LESS_EQUAL;
    case 3u:
        return NVMTL_CMP_GREATER;
    case 4u:
        return NVMTL_CMP_GREATER_EQUAL;
    case 5u:
        return NVMTL_CMP_EQUAL;
    case 6u:
        return NVMTL_CMP_NOT_EQUAL;
    case 7u:
        return NVMTL_CMP_ALWAYS;
    case 8u:
        return NVMTL_CMP_NEVER;
    default:
        return NVMTL_CMP_NEVER;
    }
}

static NVMTLBorderColor mapAirInlineBorderColor(uint8_t bc) {
    switch (bc) {
    case 1u:
        return NVMTL_BORDER_OPAQUE_BLACK;
    case 2u:
        return NVMTL_BORDER_OPAQUE_WHITE;
    default:
        return NVMTL_BORDER_TRANSPARENT_BLACK;
    }
}

- (uint32_t)allocateInlineSamplerHandle:(const NVAirInlineSampler *)desc {
    if (!desc) {
        return 0u;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    if (![self ensureDescriptorPoolLocked] || !_descriptorCpu) {
        return 0u;
    }
    auto it = _inlineSamplerHandles.find(desc->raw_bits);
    if (it != _inlineSamplerHandles.end()) {
        return it->second;
    }

    NVMTLSamplerDesc sd {};
    sd.addr_u = mapAirInlineAddressMode(desc->addr_u, desc->border_color);
    sd.addr_v = mapAirInlineAddressMode(desc->addr_v, desc->border_color);
    sd.addr_w = mapAirInlineAddressMode(desc->addr_w, desc->border_color);
    sd.mag_filter = desc->mag_filter ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    sd.min_filter = desc->min_filter ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    if (desc->mip_filter == 2u) {
        sd.mip_filter = NVMTL_MIP_FILTER_LINEAR;
    } else if (desc->mip_filter == 1u) {
        sd.mip_filter = NVMTL_MIP_FILTER_NEAREST;
    } else {
        sd.mip_filter = NVMTL_MIP_FILTER_NONE;
    }
    sd.max_anisotropy = desc->max_anisotropy ? desc->max_anisotropy : 1u;
    sd.normalized_coords = desc->normalized_coords;
    sd.lod_min_clamp = std::isfinite(desc->lod_min_clamp) ? desc->lod_min_clamp : 0.0f;
    sd.lod_max_clamp = std::isfinite(desc->lod_max_clamp) ? desc->lod_max_clamp : 15.0f;
    sd.border_color = mapAirInlineBorderColor(desc->border_color);
    sd.compare_enable = (desc->compare_func >= 1u && desc->compare_func <= 7u);
    sd.compare_func = mapAirInlineCompareFunc(desc->compare_func);

    NVMTLTscDesc tsc {};
    nvmtl_sampler_pack_tsc(&_hwInfo, &sd, &tsc);
    uint32_t slot = [self allocTscSlotLocked:&tsc];
    uint32_t handle = (slot & 0xfffu) << 20u;
    if (handle)
        _inlineSamplerHandles[desc->raw_bits] = handle;
    return handle;
}

- (uint32_t)resolveClampedSamplerHandle:(nullable id<MTLSamplerState>)sampler
                            lodMinClamp:(float)lodMin
                            lodMaxClamp:(float)lodMax
                          transientSlot:(uint32_t *)transientSlot {
    *transientSlot = 0;
    if (!sampler || ![sampler isKindOfClass:[NVMTLSamplerState class]]) {
        return 0u;
    }
    NVMTLSamplerState *nvSamp = static_cast<NVMTLSamplerState *>(sampler);
    NVMTLSamplerDesc sd = nvSamp.samplerDesc;
    if (sd.mip_filter == NVMTL_MIP_FILTER_NONE || (sd.lod_min_clamp == lodMin && sd.lod_max_clamp == lodMax)) {
        return (nvSamp.tscSlot & 0xfffu) << 20u;
    }
    sd.lod_min_clamp = lodMin;
    sd.lod_max_clamp = lodMax;
    NVMTLTscDesc tsc {};
    nvmtl_sampler_pack_tsc(&_hwInfo, &sd, &tsc);

    NVMTLTscKey key {};
    memcpy(key.bits, tsc.bits, sizeof(key.bits));

    std::lock_guard<std::mutex> lock(_poolLock);
    if (![self ensureDescriptorPoolLocked] || !_descriptorCpu) {
        return 0u;
    }
    auto it = _clampedTscHandles.find(key);
    if (it != _clampedTscHandles.end()) {
        return it->second;
    }
    uint32_t slot = [self allocTscSlotLocked:&tsc];
    if (slot == 0u) {
        return 0u;
    }
    uint32_t handle = (slot & 0xfffu) << 20u;
    if (_clampedTscHandles.size() < kClampedTscCacheMax) {
        _clampedTscHandles[key] = handle;
    } else {
        *transientSlot = slot;
    }
    return handle;
}

- (BOOL)allocFenceSemSlot:(uint32_t *)outSlot
                    gpuVa:(uint64_t *)outVa
            backingBuffer:(NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outBuf {
    if (!outSlot || !outVa) {
        return NO;
    }
    *outSlot = 0u;
    *outVa = 0u;
    if (outBuf) {
        *outBuf = nil;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    if (!_fenceSemBuffer) {
        NVMTLBuffer *buf = [[NVMTLBuffer alloc] initWithDevice:self
                                                        length:kFenceSemPoolBytes
                                                       options:MTLResourceStorageModeShared
                                                         bytes:nullptr
                                                        noCopy:NO
                                                   deallocator:nil];
        if (!buf || ![buf contents] || [buf gpuAddress] == 0u) {
            return NO;
        }
        memset([buf contents], 0, kFenceSemPoolBytes);
        _fenceSemBuffer = buf;
        _fenceSemCpu = static_cast<uint32_t *>([buf contents]);
        _fenceSemGpu = [buf gpuAddress];
        _nextFenceSemSlot = 0u;
    }
    uint32_t slot = 0u;
    if (!_freeFenceSemSlots.empty()) {
        slot = _freeFenceSemSlots.back();
        _freeFenceSemSlots.pop_back();
    } else if (_nextFenceSemSlot < kFenceSemCapacity) {
        slot = _nextFenceSemSlot++;
    } else {
        return NO;
    }
    __atomic_store_n(&_fenceSemCpu[slot], 0u, __ATOMIC_RELEASE);
    *outSlot = slot;
    *outVa = _fenceSemGpu + static_cast<uint64_t>(slot) * sizeof(uint32_t);
    if (outBuf) {
        *outBuf = _fenceSemBuffer;
    }
    return YES;
}

- (void)freeFenceSemSlot:(uint32_t)slot {
    std::lock_guard<std::mutex> lock(_poolLock);
    if (_fenceSemCpu && slot < _nextFenceSemSlot) {
        __atomic_store_n(&_fenceSemCpu[slot], 0u, __ATOMIC_RELEASE);
        _freeFenceSemSlots.push_back(slot);
    }
}

static bool copySurfaceRegionRows(IOSurfaceRef surface,
                                  NSUInteger plane,
                                  uint8_t *stage,
                                  size_t surfPitch,
                                  size_t stagePitch,
                                  size_t srcXBytes,
                                  size_t srcY,
                                  size_t rowBytes,
                                  size_t height,
                                  bool toSurface) {
    const IOSurfaceLockOptions flags = toSurface ? 0 : kIOSurfaceLockReadOnly;
    if (IOSurfaceLock(surface, flags, nullptr) != kIOReturnSuccess) {
        return false;
    }
    auto *base = static_cast<uint8_t *>(IOSurfaceGetPlaneCount(surface) ? IOSurfaceGetBaseAddressOfPlane(surface, plane)
                                                                        : IOSurfaceGetBaseAddress(surface));
    if (base) {
        for (size_t row = 0; row < height; ++row) {
            uint8_t *mapped = base + (srcY + row) * surfPitch + srcXBytes;
            uint8_t *staged = stage + row * stagePitch;
            memcpy(toSurface ? mapped : staged, toSurface ? staged : mapped, rowBytes);
        }
    }
    return IOSurfaceUnlock(surface, flags, nullptr) == kIOReturnSuccess && base;
}

- (BOOL)syncVramIOSurfaceTexture:(NVMTLTexture *)tex toSysmem:(BOOL)toSysmem {
    const NVMTLTextureLayout *layout = tex ? tex.hwLayout : nullptr;
    if (!layout || layout->width == 0u || layout->height == 0u) {
        return NO;
    }
    return [self syncVramIOSurfaceTexture:tex
                                 toSysmem:toSysmem
                                   region:MTLRegionMake2D(0u, 0u, layout->width, layout->height)];
}

- (BOOL)syncVramIOSurfaceTexture:(NVMTLTexture *)tex toSysmem:(BOOL)toSysmem region:(MTLRegion)region {
    if (!tex || !tex.surfaceRef || !tex.isVramBacked) {
        return NO;
    }
    const NVMTLTextureLayout *layout = tex.hwLayout;
    if (!layout || layout->width == 0u || layout->height == 0u || tex.textureGpuVa == 0u) {
        return NO;
    }
    IOSurfaceRef surf = tex.surfaceRef;
    const NSUInteger plane = [tex iosurfacePlane];
    const size_t planes = IOSurfaceGetPlaneCount(surf);
    if (planes ? plane >= planes : plane != 0u) {
        return NO;
    }
    const size_t surfPitch = planes ? IOSurfaceGetBytesPerRowOfPlane(surf, plane) : IOSurfaceGetBytesPerRow(surf);
    const size_t height = planes ? IOSurfaceGetHeightOfPlane(surf, plane) : IOSurfaceGetHeight(surf);
    const size_t width = planes ? IOSurfaceGetWidthOfPlane(surf, plane) : IOSurfaceGetWidth(surf);
    const size_t bpp = planes ? IOSurfaceGetBytesPerElementOfPlane(surf, plane) : IOSurfaceGetBytesPerElement(surf);
    NVMTLFormatInfo format {};
    if (!nvmtl_format_lookup(tex.pixelFormat, &format) ||
        format.block_width != 1u ||
        format.block_height != 1u ||
        !bpp ||
        !surfPitch ||
        bpp != format.block_bytes ||
        layout->width > width ||
        layout->height > height ||
        layout->width > surfPitch / bpp ||
        layout->height > IOSurfaceGetAllocSize(surf) / surfPitch) {
        return NO;
    }
    const size_t rx = std::min<size_t>(region.origin.x, layout->width);
    const size_t ry = std::min<size_t>(region.origin.y, layout->height);
    const size_t rw = std::min<size_t>(region.size.width, layout->width - rx);
    const size_t rh = std::min<size_t>(region.size.height, layout->height - ry);
    if (rw == 0u || rh == 0u) {
        return YES;
    }
    const bool isFull = (rx == 0u && ry == 0u && rw == layout->width && rh == layout->height);
    const size_t rowBytes = rw * bpp;
    const size_t stagePitch = isFull ? surfPitch : ((rowBytes + 255u) & ~static_cast<size_t>(255u));
    const size_t totalBytes = stagePitch * rh;

    BOOL pooledTransient = NO;
    BOOL pooledReadback = NO;
    NVMTLBuffer *stage = nil;
    if (!toSysmem) {
        stage = [self acquireTransientSlabMinBytes:totalBytes];
        if (stage && [stage contents] && [stage gpuAddress] != 0u) {
            pooledTransient = YES;
        } else {
            stage = nil;
        }
    } else {
        // Reuse a cached-sysmem staging buffer across readbacks/screenshots to avoid per-frame
        // IOAccel+RM allocation stalls while keeping full CPU cached memcpy throughput.
        {
            std::lock_guard<std::mutex> rbLock(_readbackPoolLock);
            NSUInteger bestIdx = NSNotFound;
            NSUInteger bestLen = NSUIntegerMax;
            const NSUInteger count = _freeReadbackStages ? _freeReadbackStages.count : 0u;
            for (NSUInteger i = 0u; i < count; ++i) {
                NVMTLBuffer *cand = _freeReadbackStages[i];
                const NSUInteger clen = cand.length;
                if (clen >= totalBytes && clen < bestLen) {
                    bestLen = clen;
                    bestIdx = i;
                }
            }
            if (bestIdx != NSNotFound) {
                stage = _freeReadbackStages[bestIdx];
                [_freeReadbackStages removeObjectAtIndex:bestIdx];
                pooledReadback = YES;
            }
        }
        if (!stage) {
            const size_t allocBytes = (totalBytes + 65535u) & ~static_cast<size_t>(65535u);
            stage = [[NVMTLBuffer alloc] initWithDevice:self
                                                 length:allocBytes
                                                options:MTLResourceStorageModeShared
                                                  bytes:nullptr
                                                 noCopy:NO
                                            deallocator:nil];
            if (stage && [stage contents] && [stage gpuAddress] != 0u && allocBytes <= (32u << 20)) {
                pooledReadback = YES;
            }
        }
    }
    if (!stage) {
        stage = [[NVMTLBuffer alloc] initWithDevice:self
                                             length:totalBytes
                                            options:MTLResourceStorageModeShared
                                              bytes:nullptr
                                             noCopy:NO
                                        deallocator:nil];
    }
    if (!stage || ![stage contents] || [stage gpuAddress] == 0u) {
        return NO;
    }

    auto releaseStage = [&]() {
        if (pooledTransient) {
            [self recycleTransientSlab:stage];
        } else if (pooledReadback && stage && stage.length <= (32u << 20)) {
            std::lock_guard<std::mutex> rbLock(_readbackPoolLock);
            if (_freeReadbackStages) {
                if (_freeReadbackStages.count >= 2u) {
                    [_freeReadbackStages removeObjectAtIndex:0u];
                }
                [_freeReadbackStages addObject:stage];
            }
        }
    };

    uint8_t *staged = static_cast<uint8_t *>([stage contents]);
    if (!toSysmem &&
        !copySurfaceRegionRows(surf, plane, staged, surfPitch, stagePitch, rx * bpp, ry, rowBytes, rh, false)) {
        releaseStage();
        return NO;
    }
    if (!toSysmem) {
#if defined(__x86_64__)
        __builtin_ia32_sfence();
#endif
        std::atomic_thread_fence(std::memory_order_release);
    }

    // Use a dedicated queue/lock so synchronous waitUntilCompleted never blocks shader uploads or pool zeroing.
    std::lock_guard<std::mutex> syncLock(_surfaceSyncLock);
    if (!_surfaceSyncQueue) {
        _surfaceSyncQueue = [[NVMTLCommandQueue alloc] initAsyncCopyQueueWithDevice:self maxCommandBufferCount:16u];
        if (!_surfaceSyncQueue) {
            releaseStage();
            return NO;
        }
    }
    id<MTLCommandBuffer> cb = [_surfaceSyncQueue commandBuffer];
    id<MTLBlitCommandEncoder> blit = cb ? [cb blitCommandEncoder] : nil;
    if (!cb || !blit) {
        releaseStage();
        return NO;
    }
    if (toSysmem) {
        [blit copyFromTexture:static_cast<id<MTLTexture>>(tex)
                         sourceSlice:0u
                         sourceLevel:0u
                        sourceOrigin:MTLOriginMake(rx, ry, 0u)
                          sourceSize:MTLSizeMake(rw, rh, 1u)
                            toBuffer:static_cast<id<MTLBuffer>>(stage)
                   destinationOffset:0u
              destinationBytesPerRow:stagePitch
            destinationBytesPerImage:totalBytes];
    } else {
        [blit copyFromBuffer:static_cast<id<MTLBuffer>>(stage)
                   sourceOffset:0u
              sourceBytesPerRow:stagePitch
            sourceBytesPerImage:totalBytes
                     sourceSize:MTLSizeMake(rw, rh, 1u)
                      toTexture:static_cast<id<MTLTexture>>(tex)
               destinationSlice:0u
               destinationLevel:0u
              destinationOrigin:MTLOriginMake(rx, ry, 0u)];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const BOOL ok = (cb.status == MTLCommandBufferStatusCompleted && !cb.error) &&
                    (!toSysmem ||
                     copySurfaceRegionRows(surf, plane, staged, surfPitch, stagePitch, rx * bpp, ry, rowBytes, rh, true));
    releaseStage();
    return ok;
}

- (BOOL)uploadShaderBytesToPrivateSlab:(NVMTLBuffer *)dstSlab
                                offset:(size_t)dstOff
                                   sph:(const void *_Nullable)sph
                              sphBytes:(size_t)sphBytes
                                  code:(const void *)code
                             codeBytes:(size_t)codeBytes
                                 gsSph:(const void *_Nullable)gsSph
                              gsSphOff:(size_t)gsSphOff
                            gsSphBytes:(size_t)gsSphBytes
                                rodata:(const void *_Nullable)rodata
                             rodataOff:(size_t)rodataOff
                           rodataBytes:(size_t)rodataBytes {
    size_t totalBytes = sphBytes + codeBytes;
    if (gsSph && gsSphBytes > 0u && gsSphOff + gsSphBytes > totalBytes) {
        totalBytes = gsSphOff + gsSphBytes;
    }
    if (rodata && rodataBytes > 0u && rodataOff + rodataBytes > totalBytes) {
        totalBytes = rodataOff + rodataBytes;
    }
    if (!dstSlab || totalBytes == 0u) {
        return NO;
    }
    std::lock_guard<std::mutex> uploadLock(_shaderUploadLock);
    if (!_shaderUploadQueue) {
        _shaderUploadQueue = [[NVMTLCommandQueue alloc] initAsyncCopyQueueWithDevice:self maxCommandBufferCount:64u];
        if (!_shaderUploadQueue) {
            return NO;
        }
    }
    NVMTLBuffer *stage = [self acquireTransientSlabMinBytes:totalBytes];
    if (!stage || ![stage contents] || [stage gpuAddress] == 0u) {
        return NO;
    }

    uint8_t *stageCpu = static_cast<uint8_t *>([stage contents]);
    memset(stageCpu, 0, totalBytes);
    if (sph && sphBytes > 0u) {
        memcpy(stageCpu, sph, sphBytes);
    }
    memcpy(stageCpu + sphBytes, code, codeBytes);
    if (gsSph && gsSphBytes > 0u) {
        memcpy(stageCpu + gsSphOff, gsSph, gsSphBytes);
    }
    if (rodata && rodataBytes > 0u) {
        memcpy(stageCpu + rodataOff, rodata, rodataBytes);
    }
#if defined(__x86_64__)
    __builtin_ia32_sfence();
#endif
    std::atomic_thread_fence(std::memory_order_release);

    id<MTLCommandBuffer> cb = [_shaderUploadQueue commandBuffer];
    id<MTLBlitCommandEncoder> blit = cb ? [cb blitCommandEncoder] : nil;
    if (!cb || !blit) {
        [self recycleTransientSlab:stage];
        return NO;
    }
    [blit copyFromBuffer:static_cast<id<MTLBuffer>>(stage)
             sourceOffset:0u
                 toBuffer:static_cast<id<MTLBuffer>>(dstSlab)
        destinationOffset:dstOff
                     size:totalBytes];
    [blit endEncoding];
    [cb commit];
    // Complete shader upload before exposing the program VA so cross-channel consumers never fetch stale code.
    [cb waitUntilCompleted];
    [self recycleTransientSlab:stage];
    return cb.status == MTLCommandBufferStatusCompleted && !cb.error;
}

- (BOOL)fillPrivateBuffer:(NVMTLBuffer *)dstBuffer value:(uint8_t)value length:(NSUInteger)length {
    if (!dstBuffer || length == 0u) {
        return NO;
    }
    std::lock_guard<std::mutex> uploadLock(_shaderUploadLock);
    if (!_shaderUploadQueue) {
        _shaderUploadQueue = [[NVMTLCommandQueue alloc] initAsyncCopyQueueWithDevice:self maxCommandBufferCount:16u];
        if (!_shaderUploadQueue) {
            return NO;
        }
    }
    id<MTLCommandBuffer> cb = [_shaderUploadQueue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!cb || !blit) {
        return NO;
    }
    [blit fillBuffer:static_cast<id<MTLBuffer>>(dstBuffer) range:NSMakeRange(0u, length) value:value];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted && !cb.error;
}

- (NVMTLShaderCodeSlice)uploadShaderResult:(const NVAirShaderResult *)result includeSph:(BOOL)includeSph {
    NVMTLShaderCodeSlice slice {};
    if (!result || !result->code || result->code_size == 0u) {
        return slice;
    }

    const size_t sphBytes = includeSph ? sizeof(result->sph) : 0u;
    const bool hasGsSph = includeSph && result->has_gs_sph;
    const size_t gsSphBytes = hasGsSph ? sizeof(result->gs_sph) : 0u;
    const size_t gsSphOff = hasGsSph ? alignUp(sphBytes + static_cast<size_t>(result->code_size), 256u) : 0u;
    const size_t afterCode = hasGsSph ? (gsSphOff + gsSphBytes) : (sphBytes + static_cast<size_t>(result->code_size));
    const bool hasRodata = (result->rodata != nullptr && result->rodata_size > 0u);
    const size_t rodataBytes = hasRodata ? static_cast<size_t>(result->rodata_size) : 0u;
    const size_t rodataOff = hasRodata ? alignUp(afterCode, 256u) : 0u;
    const size_t totalBytes = hasRodata ? (rodataOff + rodataBytes) : afterCode;

    NVMTLBuffer *targetSlab = nil;
    uint8_t *targetCpu = nullptr;
    uint64_t targetGpuVa = 0u;
    size_t targetOff = 0u;
    BOOL targetPrivate = NO;
    const bool wantSph = includeSph ? true : false;
    const bool cacheable = !result->rodata_size && result->code_size <= 128u * 1024u;
    const uint64_t uploadHash = cacheable ? nvmtlHashShaderUpload(*result, wantSph) : 0ull;

    {
        std::lock_guard<std::mutex> lock(_poolLock);
        if (cacheable) {
            for (const auto &upload : _recentUploads) {
                if (upload.matches(*result, wantSph, uploadHash)) {
                    return upload.slice;
                }
            }
        }
        size_t off = alignUp(_shaderCursor, 256u);
        if (!_activeShaderSlab || off + totalBytes > _activeShaderCap) {
            size_t slabBytes = alignUp(totalBytes > kShaderSlabSize ? totalBytes : kShaderSlabSize, 2u * 1024u * 1024u);
            NVMTLBuffer *newSlab = [[NVMTLBuffer alloc] initWithDevice:self
                                                                length:slabBytes
                                                               options:MTLResourceStorageModePrivate
                                                                 bytes:nullptr
                                                                noCopy:NO
                                                           deallocator:nil];
            BOOL isPriv = YES;
            if (!newSlab || [newSlab gpuAddress] == 0u) {
                isPriv = NO;
                newSlab = [[NVMTLBuffer alloc] initWithDevice:self
                                                       length:slabBytes
                                                      options:MTLResourceStorageModeShared
                                                        bytes:nullptr
                                                       noCopy:NO
                                                  deallocator:nil];
                if (!newSlab || ![newSlab contents] || [newSlab gpuAddress] == 0u) {
                    return slice;
                }
            }
            [_shaderSlabs addObject:newSlab];
            _activeShaderSlab = newSlab;
            _activeShaderIsPrivate = isPriv;
            _activeShaderCpu = isPriv ? nullptr : static_cast<uint8_t *>([newSlab contents]);
            _activeShaderGpu = [newSlab gpuAddress];
            _activeShaderCap = slabBytes;
            _shaderCursor = 0u;
            off = 0u;
        }

        targetSlab = _activeShaderSlab;
        targetCpu = _activeShaderCpu;
        targetGpuVa = _activeShaderGpu + off;
        targetOff = off;
        targetPrivate = _activeShaderIsPrivate;
        _shaderCursor = off + totalBytes;
    }

    if (targetPrivate) {
        if (![self uploadShaderBytesToPrivateSlab:targetSlab
                                           offset:targetOff
                                              sph:(includeSph ? result->sph : nullptr)sphBytes:sphBytes
                                             code:result->code
                                        codeBytes:result->code_size
                                            gsSph:(hasGsSph ? result->gs_sph : nullptr)gsSphOff:gsSphOff
                                       gsSphBytes:gsSphBytes
                                           rodata:(hasRodata ? result->rodata : nullptr)rodataOff:rodataOff
                                      rodataBytes:rodataBytes]) {
            return slice;
        }
    } else if (targetCpu) {
        uint8_t *dst = targetCpu + targetOff;
        if (includeSph) {
            memcpy(dst, result->sph, sphBytes);
        }
        memcpy(dst + sphBytes, result->code, result->code_size);
        if (hasGsSph) {
            memcpy(dst + gsSphOff, result->gs_sph, gsSphBytes);
        }
        if (hasRodata) {
            memcpy(dst + rodataOff, result->rodata, rodataBytes);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    } else {
        return slice;
    }

    _shaderSlabGeneration.fetch_add(1u, std::memory_order_release);

    slice.backingBuffer = targetSlab;
    slice.gpuVa = targetGpuVa;
    slice.gsHdrGpuVa = hasGsSph ? (targetGpuVa + gsSphOff) : 0u;
    slice.rodataGpuVa = hasRodata ? (targetGpuVa + rodataOff) : 0u;
    slice.totalSize = static_cast<uint32_t>(sphBytes + static_cast<size_t>(result->code_size));
    slice.numGprs = result->num_gprs;
    slice.smemSize = result->smem_size;
    slice.localSize[0] = result->local_size[0];
    slice.localSize[1] = result->local_size[1];
    slice.localSize[2] = result->local_size[2];
    slice.valid = true;
    // The device owns append-only slabs. Publish only after the copy and generation update have completed.
    if (cacheable) {
        NSData *code = [[NSData alloc] initWithBytes:result->code length:result->code_size];
        if (code) {
            std::lock_guard<std::mutex> lock(_poolLock);
            auto &upload = _recentUploads[_nextUpload];
            upload.code = code;
            upload.hash = uploadHash;
            upload.stage = static_cast<uint32_t>(result->stage);
            upload.codeSize = result->code_size;
            upload.includeSph = wantSph;
            upload.hasGsSph = hasGsSph;
            if (wantSph) {
                memcpy(upload.sph, result->sph, sizeof(upload.sph));
                if (hasGsSph) {
                    memcpy(upload.gsSph, result->gs_sph, sizeof(upload.gsSph));
                }
            }
            upload.slice = slice;
            _nextUpload = (_nextUpload + 1u) % std::size(_recentUploads);
        }
    }
    return slice;
}

- (NVMTLShaderCodeSlice)builtinShaderSlice:(NVAirBuiltinShader)kind {
    const uint32_t idx = static_cast<uint32_t>(kind);
    if (idx >= 20u || !_airCompiler) {
        NVMTLShaderCodeSlice empty {};
        return empty;
    }

    std::lock_guard<std::mutex> lock(_builtinLock);
    if (_builtinSlices[idx].valid) {
        return _builtinSlices[idx];
    }

    NVAirShaderResult *res = nullptr;
    if (nvair_compile_builtin_shader(_airCompiler, kind, &res) != NVAIR_OK || !res) {
        if (res) {
            nvair_result_destroy(res);
        }
        NVMTLShaderCodeSlice empty {};
        return empty;
    }

    BOOL isComputeBuiltin = (kind == NVAIR_BUILTIN_INDIRECT_DISPATCH_PREP_CS ||
                             kind == NVAIR_BUILTIN_ICB_COMPUTE_PREP_CS ||
                             kind == NVAIR_BUILTIN_ICB_RENDER_PREP_CS ||
                             kind == NVAIR_BUILTIN_BUFFER_COPY_CS ||
                             kind == NVAIR_BUILTIN_BUFFER_FILL_CS ||
                             kind == NVAIR_BUILTIN_TEX_COPY_2D_F32_CS ||
                             kind == NVAIR_BUILTIN_TEX_COPY_2D_U32_CS ||
                             kind == NVAIR_BUILTIN_TEX_COPY_2D_I32_CS);
    NVMTLShaderCodeSlice slice = [self uploadShaderResult:res includeSph:!isComputeBuiltin];
    if (kind == NVAIR_BUILTIN_INDIRECT_DISPATCH_PREP_CS && slice.valid) {
        _builtinIndirectPrepResult = res;
    } else if (kind == NVAIR_BUILTIN_ICB_COMPUTE_PREP_CS && slice.valid) {
        _builtinIcbComputePrepResult = res;
    } else if (kind == NVAIR_BUILTIN_ICB_RENDER_PREP_CS && slice.valid) {
        _builtinIcbRenderPrepResult = res;
    } else if (kind == NVAIR_BUILTIN_BUFFER_COPY_CS && slice.valid) {
        _builtinBufferCopyResult = res;
    } else if (kind == NVAIR_BUILTIN_BUFFER_FILL_CS && slice.valid) {
        _builtinBufferFillResult = res;
    } else if ((kind == NVAIR_BUILTIN_TEX_COPY_2D_F32_CS ||
                kind == NVAIR_BUILTIN_TEX_COPY_2D_U32_CS ||
                kind == NVAIR_BUILTIN_TEX_COPY_2D_I32_CS) &&
               slice.valid) {
        _builtinTexCopy2dResult[static_cast<uint32_t>(kind) - static_cast<uint32_t>(NVAIR_BUILTIN_TEX_COPY_2D_F32_CS)] =
            res;
    } else {
        nvair_result_destroy(res);
    }
    if (slice.valid) {
        _builtinSlices[idx] = slice;
    }
    return slice;
}

- (const NVAirShaderResult *_Nullable)builtinIndirectDispatchPrepResult {
    NVMTLShaderCodeSlice slice = [self builtinShaderSlice:NVAIR_BUILTIN_INDIRECT_DISPATCH_PREP_CS];
    if (!slice.valid) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(_builtinLock);
    return _builtinIndirectPrepResult;
}

- (const NVAirShaderResult *_Nullable)builtinIcbComputePrepResult {
    NVMTLShaderCodeSlice slice = [self builtinShaderSlice:NVAIR_BUILTIN_ICB_COMPUTE_PREP_CS];
    if (!slice.valid) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(_builtinLock);
    return _builtinIcbComputePrepResult;
}

- (const NVAirShaderResult *_Nullable)builtinIcbRenderPrepResult {
    NVMTLShaderCodeSlice slice = [self builtinShaderSlice:NVAIR_BUILTIN_ICB_RENDER_PREP_CS];
    if (!slice.valid) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(_builtinLock);
    return _builtinIcbRenderPrepResult;
}

- (const NVAirShaderResult *_Nullable)builtinBufferCopyResult {
    NVMTLShaderCodeSlice slice = [self builtinShaderSlice:NVAIR_BUILTIN_BUFFER_COPY_CS];
    if (!slice.valid) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(_builtinLock);
    return _builtinBufferCopyResult;
}

- (const NVAirShaderResult *_Nullable)builtinBufferFillResult {
    NVMTLShaderCodeSlice slice = [self builtinShaderSlice:NVAIR_BUILTIN_BUFFER_FILL_CS];
    if (!slice.valid) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(_builtinLock);
    return _builtinBufferFillResult;
}

- (const NVAirShaderResult *_Nullable)builtinTexCopy2dResultForKind:(NVAirBuiltinShader)kind {
    if (kind != NVAIR_BUILTIN_TEX_COPY_2D_F32_CS &&
        kind != NVAIR_BUILTIN_TEX_COPY_2D_U32_CS &&
        kind != NVAIR_BUILTIN_TEX_COPY_2D_I32_CS) {
        return nullptr;
    }
    NVMTLShaderCodeSlice slice = [self builtinShaderSlice:kind];
    if (!slice.valid) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(_builtinLock);
    return _builtinTexCopy2dResult[static_cast<uint32_t>(kind) -
                                   static_cast<uint32_t>(NVAIR_BUILTIN_TEX_COPY_2D_F32_CS)];
}

- (NVMTLGpuSlabAlloc)allocPersistentGpuBytes:(size_t)size align:(size_t)align {
    NVMTLGpuSlabAlloc out {};
    if (size == 0u) {
        return out;
    }
    if (align < 16u) {
        align = 16u;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    if (!_persistentSlabs) {
        _persistentSlabs = [NSMutableArray array];
    }
    if ((align & (align - 1u)) || _persistentCursor > SIZE_MAX - (align - 1u) || size > SIZE_MAX - 65535u) {
        return out;
    }
    size_t off = alignUp(_persistentCursor, align);
    if (!_activePersistentSlab || off > _persistentCap || size > _persistentCap - off) {
        size_t slabBytes = alignUp(size > (256u * 1024u) ? size : (256u * 1024u), 65536u);
        NVMTLBuffer *slab = nil;
        if (_staticBar1) {
            slab = [[NVMTLBuffer alloc] initBar1VramWithDevice:self length:slabBytes];
        }
        if (!slab) {
            slab = [[NVMTLBuffer alloc]
                initWithDevice:self
                        length:slabBytes
                       options:(MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined)
                         bytes:nullptr
                        noCopy:NO
                   deallocator:nil];
        }
        if (!slab || ![slab contents] || [slab gpuAddress] == 0u) {
            return out;
        }
        [_persistentSlabs addObject:slab];
        _activePersistentSlab = slab;
        _persistentCpu = static_cast<uint8_t *>([slab contents]);
        _persistentGpu = [slab gpuAddress];
        _persistentCap = slabBytes;
        _persistentCursor = 0u;
        off = 0u;
    }
    _persistentCursor = off + size;
    out.gpuVa = _persistentGpu + off;
    out.cpuPtr = _persistentCpu + off;
    out.size = size;
    out.valid = true;
    return out;
}

- (uint64_t)publishComputeTemplate:(const NVAirIcbComputeTemplate *)data shader:(const NVAirShaderResult *)shader {
    NVMTLGpuSlabAlloc slot = [self allocPersistentGpuBytes:sizeof(*data) align:256u];
    if (!slot.valid) {
        return 0u;
    }
    memcpy(slot.cpuPtr, data, sizeof(*data));
    // GPU-written pipeline IDs can reference any template in these device-lifetime slabs.
    std::lock_guard<std::mutex> lock(_poolLock);
    _icbSlmBytesPerLane = MAX(_icbSlmBytesPerLane, shader->slm_size);
    _icbCrsBytesPerWarp = MAX(_icbCrsBytesPerWarp, shader->crs_size);
    return slot.gpuVa;
}

- (void)trackComputeTemplates:(NVMTLCommandBuffer *)commandBuffer {
    NSArray<NVMTLBuffer *> *templates;
    NSArray<NVMTLBuffer *> *shaders;
    uint32_t slm, crs;
    {
        std::lock_guard<std::mutex> lock(_poolLock);
        templates = [_persistentSlabs copy];
        shaders = [_shaderSlabs copy];
        slm = _icbSlmBytesPerLane;
        crs = _icbCrsBytesPerWarp;
    }
    [commandBuffer recordSlmForBytesPerLane:slm crsBytesPerWarp:crs];
    for (NVMTLBuffer *buffer in templates) {
        [commandBuffer trackResource:buffer access:kNVMTLResAccessRead];
    }
    for (NVMTLBuffer *buffer in shaders) {
        [commandBuffer trackResource:buffer access:kNVMTLResAccessRead];
    }
}

- (NSArray<NVMTLBuffer *> *)persistentTemplateSlabs NS_RETURNS_RETAINED {
    std::lock_guard<std::mutex> lock(_poolLock);
    return _persistentSlabs ? [_persistentSlabs copy] : @[];
}

- (NSArray<NVMTLBuffer *> *)shaderSlabsSnapshot NS_RETURNS_RETAINED {
    std::lock_guard<std::mutex> lock(_poolLock);
    return _shaderSlabs ? [_shaderSlabs copy] : @[];
}

- (nullable NVMTLBuffer *)acquireTransientSlabMinBytes:(size_t)minBytes NS_RETURNS_RETAINED {
    if (minBytes > SIZE_MAX - 4095u) {
        return nil;
    }
    const size_t defaultSlabBytes = _staticBar1 ? kTransientSlabBytes : kTransientBar1SlabBytes;
    const size_t wantBytes = alignUp(std::max(minBytes, defaultSlabBytes), 4096u);
    {
        std::lock_guard<std::mutex> lock(_transientPoolLock);
        NSUInteger bestIdx = NSNotFound;
        NSUInteger bestCap = NSUIntegerMax;
        for (NSUInteger i = _freeTransientSlabs.count; i > 0u; --i) {
            NVMTLBuffer *candidate = _freeTransientSlabs[i - 1u];
            NSUInteger cap = [candidate length];
            if (cap >= wantBytes && cap - wantBytes <= wantBytes && cap < bestCap) {
                bestIdx = i - 1u;
                bestCap = cap;
                if (cap == wantBytes) {
                    break;
                }
            }
        }
        if (bestIdx != NSNotFound) {
            NVMTLBuffer *candidate = _freeTransientSlabs[bestIdx];
            [_freeTransientSlabs removeObjectAtIndex:bestIdx];
            if (candidate.isBar1Vram) {
                _freeBar1TransientBytes =
                    (_freeBar1TransientBytes >= bestCap) ? (_freeBar1TransientBytes - bestCap) : 0u;
            } else {
                _freeTransientBytes = (_freeTransientBytes >= bestCap) ? (_freeTransientBytes - bestCap) : 0u;
            }
            return candidate;
        }
    }
    if (_bar1WcRingCap > 0u && wantBytes <= kTransientBar1MaxSlabBytes) {
        NVMTLBuffer *bar1Slab = [[NVMTLBuffer alloc] initBar1VramWithDevice:self length:wantBytes];
        if (bar1Slab) {
            return bar1Slab;
        }
    }
    NVMTLBuffer *slab =
        [[NVMTLBuffer alloc] initWithDevice:self
                                     length:wantBytes
                                    options:(MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined)
                                      bytes:nullptr
                                     noCopy:NO
                                deallocator:nil];
    return [slab contents] && [slab gpuAddress] ? slab : nil;
}

static inline uint32_t nvmtlVramTier(uint64_t vramBytes) {
    if (vramBytes == 0ull || vramBytes >= (12ull << 30)) {
        return 3u;
    }
    if (vramBytes > (6ull << 30)) {
        return 2u;
    }
    if (vramBytes > (4ull << 30)) {
        return 1u;
    }
    return 0u;
}

static constexpr uint64_t kIdlePoolTrimNs = 2000000000ull;         // 2 s idle TTL (steady state)
static constexpr uint64_t kIdlePoolTrimPressureNs = 500000000ull;  // 500 ms idle TTL under >=65% VRAM pressure
static constexpr size_t kIdleStaticBar1Bytes = 12u * 1024u * 1024u;
static constexpr size_t kIdleStaticBar1PressureBytes = 4u * 1024u * 1024u;

- (uint32_t)vramPressureTier {
    const NVSharedStatusPage *sp = _statusPage;
    if (!sp || sp->magic != kNVStatusPageMagic) {
        return 0u;
    }
    const uint32_t tier = __atomic_load_n(&sp->vramPressureTier, __ATOMIC_ACQUIRE);
    return (tier <= 3u) ? tier : 3u;
}

- (void)releaseObjectsAsync:(nullable NSMutableArray *)batch {
    if (!batch || batch.count == 0u) {
        return;
    }
    dispatch_queue_t q = nil;
    {
        std::lock_guard<std::mutex> lock(_iosurfCacheLock);
        if (!_iosurfCacheClosed) {
            q = _iosurfTeardownQueue;
        }
    }
    if (!q) {
        [batch removeAllObjects];
        return;
    }
    dispatch_async(q, ^{
        [batch removeAllObjects];
    });
}

- (void)scheduleIdlePoolTrim {
    bool expected = false;
    if (!_idlePoolTrimScheduled.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return;
    }
    const uint32_t pressure = [self vramPressureTier];
    const uint64_t delayNs = (pressure >= 1u) ? kIdlePoolTrimPressureNs : 1000000000ull;
    __weak NVMTLDevice *weakSelf = self;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(delayNs)),
                   dispatch_get_global_queue(QOS_CLASS_UTILITY, 0),
                   ^{
                       NVMTLDevice *strongSelf = weakSelf;
                       if (strongSelf) {
                           [strongSelf sweepIdlePools];
                       }
                   });
}

- (void)sweepIdlePools {
    _idlePoolTrimScheduled.store(false, std::memory_order_release);
    const uint64_t nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    const uint32_t pressure = [self vramPressureTier];
    const uint64_t ttlNs =
        (pressure >= 2u) ? 0ull : ((pressure >= 1u) ? kIdlePoolTrimPressureNs : kIdlePoolTrimNs);
    bool reschedule = false;
    NSMutableArray *dropBatch = nil;
    auto pushDrop = [&](id obj) {
        if (!obj) {
            return;
        }
        if (!dropBatch) {
            dropBatch = [[NSMutableArray alloc] initWithCapacity:8];
        }
        [dropBatch addObject:obj];
    };

    {
        std::lock_guard<std::mutex> lock(_privTexPoolLock);
        if (!_privTexPoolClosed && _privTexPoolSlabs) {
            for (NSUInteger i = _privTexPoolSlabs.count; i > 0u; --i) {
                NVMTLPrivTexPoolSlab *s = _privTexPoolSlabs[i - 1u];
                if (s->liveCount == 0u && s->freeRanges.size() == 1u && s->freeRanges[0].first == 0u &&
                    s->freeRanges[0].second == s->capacity) {
                    if (s->idleSinceNs == 0u) {
                        s->idleSinceNs = nowNs;
                    }
                    if (ttlNs == 0ull || (nowNs >= s->idleSinceNs && (nowNs - s->idleSinceNs) >= ttlNs)) {
                        pushDrop(s);
                        [_privTexPoolSlabs removeObjectAtIndex:i - 1u];
                        if (_privTexPoolSlabCount > 0u) {
                            _privTexPoolSlabCount--;
                        }
                    } else {
                        reschedule = true;
                    }
                }
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(_bufPoolLock[2]);
        if (!_privPoolClosed) {
            if (_readyPrivSlabs) {
                for (NSUInteger i = _readyPrivSlabs.count; i > 0u; --i) {
                    NVMTLPrivatePoolSlab *s = _readyPrivSlabs[i - 1u];
                    if (s->idleSinceNs == 0u) {
                        s->idleSinceNs = nowNs;
                    }
                    if (!s->zeroing && s->liveCount.load(std::memory_order_acquire) == 0u &&
                        (ttlNs == 0ull || (nowNs >= s->idleSinceNs && (nowNs - s->idleSinceNs) >= ttlNs))) {
                        s->retired = false;
                        pushDrop(s);
                        [_readyPrivSlabs removeObjectAtIndex:i - 1u];
                        if (_privPoolSlabCount > 0u) {
                            _privPoolSlabCount--;
                        }
                    } else {
                        reschedule = true;
                    }
                }
            }
            if (_activePrivSlab && !_activePrivSlab->zeroing &&
                _activePrivSlab->liveCount.load(std::memory_order_acquire) == 0u) {
                if (_activePrivSlab->idleSinceNs == 0u) {
                    _activePrivSlab->idleSinceNs = nowNs;
                }
                if (ttlNs == 0ull ||
                    (nowNs >= _activePrivSlab->idleSinceNs && (nowNs - _activePrivSlab->idleSinceNs) >= ttlNs)) {
                    NVMTLPrivatePoolSlab *s = _activePrivSlab;
                    _activePrivSlab = nil;
                    s->retired = false;
                    pushDrop(s);
                    if (_privPoolSlabCount > 0u) {
                        _privPoolSlabCount--;
                    }
                } else {
                    reschedule = true;
                }
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(_copyStagingPoolLock);
        if (!_copyStagingPoolClosed && _freeCopyStagingTexs.count > 0u) {
            if (_copyStagingLastUsedNs == 0u) {
                _copyStagingLastUsedNs = nowNs;
            }
            if (ttlNs == 0ull ||
                (nowNs >= _copyStagingLastUsedNs && (nowNs - _copyStagingLastUsedNs) >= ttlNs)) {
                for (NVMTLTexture *t in _freeCopyStagingTexs) {
                    if (t.isPrivTexPooled) {
                        [t markPrivTexPoolRetired];
                    }
                    pushDrop(t);
                }
                [_freeCopyStagingTexs removeAllObjects];
            } else {
                reschedule = true;
            }
        }
    }

    if (_inFlightCommandBuffers.load(std::memory_order_acquire) == 0u) {
        std::lock_guard<std::mutex> lock(_transientPoolLock);
        const size_t steadyBar1Cap = (_staticBar1 || pressure >= 2u) ? 0u : kIdleBar1Bytes;
        const bool hasBar1 = (_freeBar1TransientBytes > steadyBar1Cap);
        const bool hasSysmem = (_freeTransientBytes > 0u);
        if (_inFlightCommandBuffers.load(std::memory_order_acquire) == 0u && (hasBar1 || hasSysmem)) {
            if (_transientLastUsedNs == 0u) {
                _transientLastUsedNs = nowNs;
            }
            if (ttlNs == 0ull ||
                (nowNs >= _transientLastUsedNs && (nowNs - _transientLastUsedNs) >= ttlNs)) {
                size_t keptBar1 = 0u;
                for (NSUInteger i = _freeTransientSlabs.count; i > 0u; --i) {
                    NVMTLBuffer *slab = _freeTransientSlabs[i - 1u];
                    if (slab.isBar1Vram) {
                        if (!_staticBar1 && slab.length <= (2u * kTransientBar1SlabBytes) &&
                            slab.length <= steadyBar1Cap - keptBar1) {
                            keptBar1 += slab.length;
                            continue;
                        }
                        pushDrop(slab);
                        [_freeTransientSlabs removeObjectAtIndex:i - 1u];
                    } else {
                        pushDrop(slab);
                        [_freeTransientSlabs removeObjectAtIndex:i - 1u];
                    }
                }
                _freeBar1TransientBytes = keptBar1;
                _freeTransientBytes = 0u;
            } else {
                reschedule = true;
            }
        }
    }

    [self releaseObjectsAsync:dropBatch];
    if (reschedule) {
        [self scheduleIdlePoolTrim];
    }
}

static inline size_t nvmtlIdleBar1TransientCap(bool staticBar1, uint64_t bar1WcRingCap, uint32_t pressure) {
    if (pressure >= 2u) {
        return 0u;
    }
    if (staticBar1) {
        return (pressure >= 1u) ? kIdleStaticBar1PressureBytes : kIdleStaticBar1Bytes;
    }
    if (pressure >= 1u) {
        return kIdleBar1Bytes;
    }
    return (bar1WcRingCap >= kRebarWcRingMinBytes) ? kIdleBar1RebarBytes : kIdleBar1Bytes;
}

- (void)recycleTransientSlabLocked:(NVMTLBuffer *)slab
                        evictedOut:(NSMutableArray<NVMTLBuffer *> *_Nullable *_Nullable)evictedOut {
    const NSUInteger bytes = slab.length;
    const bool local = slab.isBar1Vram;
    const size_t maxBytes = local ? kTransientBar1MaxSlabBytes : kTransientSysmemMaxSlabBytes;
    if (!bytes || bytes > maxBytes || bytes > kTransientPoolMaxBytes) {
        return;
    }
    if (local && !_inFlightCommandBuffers.load(std::memory_order_acquire)) {
        const uint32_t pressure = [self vramPressureTier];
        const size_t idleCap = nvmtlIdleBar1TransientCap(_staticBar1, _bar1WcRingCap, pressure);
        const size_t maxKeepSlab = _staticBar1 ? kIdleStaticBar1Bytes : (2u * kTransientBar1SlabBytes);
        if (bytes > maxKeepSlab || _freeBar1TransientBytes > idleCap ||
            bytes > idleCap - _freeBar1TransientBytes) {
            return;
        }
    }
    size_t &used = local ? _freeBar1TransientBytes : _freeTransientBytes;
    if (!local) {
        while (bytes > kTransientPoolMaxBytes - used) {
            NSUInteger oldestIdx = NSNotFound;
            for (NSUInteger i = 0u; i < _freeTransientSlabs.count; ++i) {
                if (!_freeTransientSlabs[i].isBar1Vram) {
                    oldestIdx = i;
                    break;
                }
            }
            if (oldestIdx == NSNotFound) {
                break;
            }
            NVMTLBuffer *old = _freeTransientSlabs[oldestIdx];
            const size_t oldLen = old.length;
            [_freeTransientSlabs removeObjectAtIndex:oldestIdx];
            used = (used >= oldLen) ? (used - oldLen) : 0u;
            if (evictedOut) {
                if (!*evictedOut) {
                    *evictedOut = [[NSMutableArray alloc] initWithCapacity:4];
                }
                [*evictedOut addObject:old];
            }
        }
    }
    if (bytes <= kTransientPoolMaxBytes - used) {
        [_freeTransientSlabs addObject:slab];
        used += bytes;
        if (!local || _staticBar1 || used > kIdleBar1Bytes) {
            _transientLastUsedNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        }
    }
}

- (void)recycleTransientSlab:(nullable NVMTLBuffer *)slab {
    if (!slab) {
        return;
    }
    NSMutableArray<NVMTLBuffer *> *evicted = nil;
    bool scheduleTrim = false;
    {
        std::lock_guard<std::mutex> lock(_transientPoolLock);
        [self recycleTransientSlabLocked:slab evictedOut:&evicted];
        const size_t steadyBar1Cap = _staticBar1 ? 0u : kIdleBar1Bytes;
        scheduleTrim = ((_freeTransientBytes > 0u || _freeBar1TransientBytes > steadyBar1Cap) &&
                        _inFlightCommandBuffers.load(std::memory_order_acquire) == 0u);
    }
    if (evicted) {
        [self releaseObjectsAsync:evicted];
    }
    if (scheduleTrim) {
        [self scheduleIdlePoolTrim];
    }
}

- (void)recycleTransientSlabs:(NSArray<NVMTLBuffer *> *)slabs {
    NSMutableArray<NVMTLBuffer *> *evicted = nil;
    bool scheduleTrim = false;
    {
        std::lock_guard<std::mutex> lock(_transientPoolLock);
        for (NVMTLBuffer *slab in slabs) {
            [self recycleTransientSlabLocked:slab evictedOut:&evicted];
        }
        const size_t steadyBar1Cap = _staticBar1 ? 0u : kIdleBar1Bytes;
        scheduleTrim = ((_freeTransientBytes > 0u || _freeBar1TransientBytes > steadyBar1Cap) &&
                        _inFlightCommandBuffers.load(std::memory_order_acquire) == 0u);
    }
    if (evicted) {
        [self releaseObjectsAsync:evicted];
    }
    if (scheduleTrim) {
        [self scheduleIdlePoolTrim];
    }
}

- (nullable NVMTLTexture *)acquireCopyStagingTextureWithFormat:(MTLPixelFormat)format
                                                         width:(uint32_t)width
                                                        height:(uint32_t)height
                                                   sampleCount:(uint32_t)sampleCount
                                                   textureType:(MTLTextureType)textureType
                                              needRenderTarget:(BOOL)needRenderTarget {
    std::vector<NVMTLTexture *> evicted;
    NVMTLTexture *found = nil;
    bool scheduleTrim = false;
    {
        std::lock_guard<std::mutex> lock(_copyStagingPoolLock);
        if (_pendingRecycleCount.load(std::memory_order_relaxed) != 0u) {
            scheduleTrim = [self drainPendingRecycleTexsLocked:evicted];
        }
        NSUInteger bestIdx = NSNotFound;
        uint64_t bestArea = UINT64_MAX;
        const uint64_t maxW = static_cast<uint64_t>(width) * 2ull;
        const uint64_t maxH = static_cast<uint64_t>(height) * 2ull;
        for (NSUInteger i = 0u; i < _freeCopyStagingTexs.count; ++i) {
            NVMTLTexture *tex = _freeCopyStagingTexs[i];
            if (tex.pixelFormat == format && tex.sampleCount == sampleCount && tex.textureType == textureType &&
                tex.mipmapLevelCount == 1u && !tex.isCompressedVram &&
                (!needRenderTarget || (tex.usage & MTLTextureUsageRenderTarget) != 0u) &&
                tex.width >= width && tex.height >= height && tex.width <= maxW && tex.height <= maxH) {
                const uint64_t area = static_cast<uint64_t>(tex.width) * static_cast<uint64_t>(tex.height);
                if (area < bestArea) {
                    bestArea = area;
                    bestIdx = i;
                }
            }
        }
        if (bestIdx != NSNotFound) {
            found = _freeCopyStagingTexs[bestIdx];
            [_freeCopyStagingTexs removeObjectAtIndex:bestIdx];
        }
        if (scheduleTrim && _freeCopyStagingTexs.count == 0u) {
            scheduleTrim = false;
        }
    }
    [self releaseEvictedTexturesAsync:evicted];
    if (scheduleTrim) {
        [self scheduleIdlePoolTrim];
    }
    return found;
}

- (nullable NVMTLTexture *)acquireExactCopyStagingTextureWithFormat:(MTLPixelFormat)format
                                                              width:(uint32_t)width
                                                             height:(uint32_t)height
                                                        sampleCount:(uint32_t)sampleCount
                                                        textureType:(MTLTextureType)textureType
                                                          mipLevels:(uint32_t)mipLevels
                                                   needStorageWrite:(BOOL)needStorageWrite {
    if (mipLevels == 0u) {
        mipLevels = 1u;
    }
    std::vector<NVMTLTexture *> evicted;
    NVMTLTexture *found = nil;
    bool scheduleTrim = false;
    {
        std::lock_guard<std::mutex> lock(_copyStagingPoolLock);
        if (_pendingRecycleCount.load(std::memory_order_relaxed) != 0u) {
            scheduleTrim = [self drainPendingRecycleTexsLocked:evicted];
        }
        for (NSUInteger i = 0u; i < _freeCopyStagingTexs.count; ++i) {
            NVMTLTexture *tex = _freeCopyStagingTexs[i];
            if (tex.pixelFormat == format && tex.sampleCount == sampleCount && tex.textureType == textureType &&
                tex.width == width && tex.height == height && tex.mipmapLevelCount == mipLevels &&
                (!needStorageWrite || (tex.usage & MTLTextureUsageShaderWrite) != 0u)) {
                found = tex;
                [_freeCopyStagingTexs removeObjectAtIndex:i];
                break;
            }
        }
        if (scheduleTrim && _freeCopyStagingTexs.count == 0u) {
            scheduleTrim = false;
        }
    }
    [self releaseEvictedTexturesAsync:evicted];
    if (scheduleTrim) {
        [self scheduleIdlePoolTrim];
    }
    return found;
}

static uint64_t copyStagingMaxBytesForDevice(uint64_t vramBytes, uint32_t pressure) {
    if (pressure >= 3u) {
        return 0ull;
    }
    static constexpr uint64_t kCaps[3][4] = {
        {64ull << 20, 96ull << 20, 128ull << 20, 192ull << 20},
        {48ull << 20, 64ull << 20, 96ull << 20, 128ull << 20},
        {16ull << 20, 32ull << 20, 32ull << 20, 48ull << 20},
    };
    return kCaps[pressure][nvmtlVramTier(vramBytes)];
}

static bool insertCopyStagingTexLocked(NSMutableArray<NVMTLTexture *> *pool,
                                       NVMTLTexture *tex,
                                       uint64_t maxTotalBytes,
                                       std::vector<NVMTLTexture *> &evictedOut,
                                       bool markEvictedRetired) {
    static constexpr NSUInteger kMaxPooledCopyStagingTexs = 64u;
    static constexpr uint64_t kMaxPooledCopyStagingBytes = 48ull * 1024ull * 1024ull;
    if (!pool || !tex || !tex.hwLayout || tex.hwLayout->size_bytes > kMaxPooledCopyStagingBytes ||
        maxTotalBytes == 0ull || tex.hwLayout->size_bytes > maxTotalBytes) {
        if (tex) {
            if (markEvictedRetired && tex.isPrivTexPooled) {
                [tex markPrivTexPoolRetired];
            }
            evictedOut.push_back(tex);
        }
        return false;
    }
    uint64_t totalBytes = 0u;
    for (NVMTLTexture *existing in pool) {
        if (existing && existing.hwLayout) {
            totalBytes += existing.hwLayout->size_bytes;
        }
    }
    const uint64_t sz = tex.hwLayout->size_bytes;
    while (pool.count > 0u &&
           (pool.count >= kMaxPooledCopyStagingTexs || totalBytes + sz > maxTotalBytes)) {
        NVMTLTexture *evicted = pool[0u];
        if (evicted && evicted.hwLayout && totalBytes >= evicted.hwLayout->size_bytes) {
            totalBytes -= evicted.hwLayout->size_bytes;
        }
        if (evicted) {
            if (evicted.isPrivTexPooled) {
                [evicted markPrivTexPoolRetired];
            }
            evictedOut.push_back(evicted);
        }
        [pool removeObjectAtIndex:0u];
    }
    [pool addObject:tex];
    return true;
}

- (bool)drainPendingRecycleTexsLocked:(std::vector<NVMTLTexture *> &)evictedOut {
    const uint64_t retired = _cbRetiredSeq.load(std::memory_order_seq_cst);
    const uint64_t maxTotalBytes = copyStagingMaxBytesForDevice(_hwInfo.vram_bytes, [self vramPressureTier]);
    bool insertedAny = false;
    while (!_pendingRecycleTexs.empty() && _pendingRecycleTexs.front().first <= retired) {
        NVMTLTexture *ready = _pendingRecycleTexs.front().second;
        const uint64_t rsz = (ready && ready.hwLayout) ? ready.hwLayout->size_bytes : 0ull;
        _pendingRecycleTexs.pop_front();
        _pendingRecycleBytes = (_pendingRecycleBytes >= rsz) ? (_pendingRecycleBytes - rsz) : 0ull;
        if (ready && ready.isPrivTexPooled) {
            // Return already-retired slab-backed shadows directly to _privTexPool without re-fencing.
            [ready markPrivTexPoolRetired];
            evictedOut.push_back(ready);
        } else if (insertCopyStagingTexLocked(_freeCopyStagingTexs, ready, maxTotalBytes, evictedOut, true)) {
            insertedAny = true;
        }
    }
    if (insertedAny) {
        _copyStagingLastUsedNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    }
    _pendingRecycleCount.store(static_cast<uint32_t>(_pendingRecycleTexs.size()), std::memory_order_seq_cst);
    return insertedAny;
}

- (nullable NVMTLTexture *)acquireExactShadowTextureWithFormat:(MTLPixelFormat)format
                                                         width:(uint32_t)width
                                                        height:(uint32_t)height
                                                   textureType:(MTLTextureType)textureType
                                                     needUsage:(MTLTextureUsage)needUsage {
    std::vector<NVMTLTexture *> evicted;
    NVMTLTexture *found = nil;
    bool scheduleTrim = false;
    {
        std::lock_guard<std::mutex> lock(_copyStagingPoolLock);
        if (_copyStagingPoolClosed) {
            return nil;
        }
        if (_pendingRecycleCount.load(std::memory_order_relaxed) != 0u) {
            scheduleTrim = [self drainPendingRecycleTexsLocked:evicted];
        }
        for (NSUInteger i = 0u; i < _freeCopyStagingTexs.count; ++i) {
            NVMTLTexture *tex = _freeCopyStagingTexs[i];
            if (tex.pixelFormat == format && tex.sampleCount == 1u && tex.textureType == textureType &&
                tex.width == width && tex.height == height && tex.mipmapLevelCount == 1u &&
                !tex.isCompressedVram && tex.hwLayout && !tex.hwLayout->is_linear &&
                (tex.usage & needUsage) == needUsage) {
                found = tex;
                [_freeCopyStagingTexs removeObjectAtIndex:i];
                break;
            }
        }
        if (scheduleTrim && _freeCopyStagingTexs.count == 0u) {
            scheduleTrim = false;
        }
    }
    [self releaseEvictedTexturesAsync:evicted];
    if (scheduleTrim) {
        [self scheduleIdlePoolTrim];
    }
    return found;
}

- (void)deferRecycleShadowTexture:(nullable NVMTLTexture *)tex {
    static constexpr uint64_t kMaxPendingRecycleBytes = 128ull * 1024ull * 1024ull;
    if (!tex || !tex.hwLayout || tex.isCompressedVram || tex.hwLayout->is_linear ||
        tex.hwLayout->size_bytes > (48ull * 1024ull * 1024ull)) {
        return;
    }
    const uint64_t sz = tex.hwLayout->size_bytes;
    // Fence recycling behind every CB submitted up to this point (no +1, so idle drops drain immediately).
    const uint64_t retireSeq = _cbSubmitSeq.load(std::memory_order_seq_cst);
    std::vector<NVMTLTexture *> evicted;
    bool scheduleTrim = false;
    {
        std::lock_guard<std::mutex> lock(_copyStagingPoolLock);
        if (_copyStagingPoolClosed) {
            return;
        }
        if ([self drainPendingRecycleTexsLocked:evicted]) {
            scheduleTrim = true;
        }
        while (!_pendingRecycleTexs.empty() &&
               (_pendingRecycleTexs.size() >= 64u || _pendingRecycleBytes + sz > kMaxPendingRecycleBytes)) {
            NVMTLTexture *drop = _pendingRecycleTexs.front().second;
            const uint64_t dsz = (drop && drop.hwLayout) ? drop.hwLayout->size_bytes : 0ull;
            evicted.push_back(drop);
            _pendingRecycleTexs.pop_front();
            _pendingRecycleBytes = (_pendingRecycleBytes >= dsz) ? (_pendingRecycleBytes - dsz) : 0ull;
        }
        _pendingRecycleTexs.emplace_back(retireSeq, tex);
        _pendingRecycleBytes += sz;
        _pendingRecycleCount.store(static_cast<uint32_t>(_pendingRecycleTexs.size()), std::memory_order_seq_cst);
        // Dekker re-check paired with commandBufferDidCompleteWithSeq: so nothing strands when idle.
        if ([self drainPendingRecycleTexsLocked:evicted]) {
            scheduleTrim = true;
        }
    }
    [self releaseEvictedTexturesAsync:evicted];
    if (scheduleTrim) {
        [self scheduleIdlePoolTrim];
    }
}

- (void)recycleCopyStagingTextures:(NSArray<NVMTLTexture *> *)textures {
    if (textures.count == 0u) {
        return;
    }
    std::vector<NVMTLTexture *> evicted;
    bool insertedAny = false;
    {
        std::lock_guard<std::mutex> lock(_copyStagingPoolLock);
        if (_copyStagingPoolClosed) {
            return;
        }
        const uint64_t maxTotalBytes = copyStagingMaxBytesForDevice(_hwInfo.vram_bytes, [self vramPressureTier]);
        for (NVMTLTexture *tex in textures) {
            // Retain slab-backed copy-staging textures in _freeCopyStagingTexs while warm to avoid
            // per-frame NVMTLTexture wrapper/TIC rebuilds and double-fencing behind _cbSubmitSeq.
            if (insertCopyStagingTexLocked(_freeCopyStagingTexs, tex, maxTotalBytes, evicted, true)) {
                insertedAny = true;
            }
        }
        if (insertedAny) {
            _copyStagingLastUsedNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        }
    }
    [self releaseEvictedTexturesAsync:evicted];
    if (insertedAny) {
        [self scheduleIdlePoolTrim];
    }
}

- (void)commandBufferDidBeginActive {
    _inFlightCommandBuffers.fetch_add(1u, std::memory_order_acq_rel);
}

- (uint64_t)commandBufferAssignCommitSeq {
    std::lock_guard<std::mutex> lock(_cbSeqLock);
    const uint64_t seq = _cbSubmitSeq.fetch_add(1u, std::memory_order_seq_cst) + 1u;
    if (seq - _cbSeqHead >= 64u) {
        _inFlightCbSeqs.emplace_back(seq, false);
    }
    return seq;
}

- (uint64_t)commandBufferDidCommit {
    _inFlightCommandBuffers.fetch_add(1u, std::memory_order_acq_rel);
    return [self commandBufferAssignCommitSeq];
}

- (void)commandBufferDidCompleteWithSeq:(uint64_t)seq {
    if (seq != 0u) {
        std::lock_guard<std::mutex> lock(_cbSeqLock);
        if (seq >= _cbSeqHead) {
            const uint64_t delta = seq - _cbSeqHead;
            if (delta < 64u) {
                _cbSeqDoneMask |= (1ull << delta);
            } else {
                for (auto &entry : _inFlightCbSeqs) {
                    if (entry.first == seq) {
                        entry.second = true;
                        break;
                    }
                }
            }
            uint64_t newRetired = 0u;
            while ((_cbSeqDoneMask & 1ull) != 0ull) {
                newRetired = _cbSeqHead;
                _cbSeqHead++;
                _cbSeqDoneMask >>= 1u;
                while (!_inFlightCbSeqs.empty() && _inFlightCbSeqs.front().first < _cbSeqHead + 64u) {
                    const uint64_t ovDelta = _inFlightCbSeqs.front().first - _cbSeqHead;
                    if (_inFlightCbSeqs.front().second) {
                        _cbSeqDoneMask |= (1ull << ovDelta);
                    }
                    _inFlightCbSeqs.pop_front();
                }
            }
            if (newRetired != 0u) {
                _cbRetiredSeq.store(newRetired, std::memory_order_seq_cst);
            }
        }
    }
    bool scheduleTrim = false;
    if (seq != 0u && _pendingRecycleCount.load(std::memory_order_seq_cst) != 0u) {
        std::vector<NVMTLTexture *> evicted;
        {
            std::lock_guard<std::mutex> lock(_copyStagingPoolLock);
            if (!_copyStagingPoolClosed) {
                if ([self drainPendingRecycleTexsLocked:evicted]) {
                    scheduleTrim = true;
                }
            }
        }
        [self releaseEvictedTexturesAsync:evicted];
    }
    if (seq != 0u && _pendingPrivTexFreeCount.load(std::memory_order_seq_cst) != 0u) {
        std::vector<NVMTLPrivTexPoolSlab *> droppedSlabs;
        {
            std::lock_guard<std::mutex> lock(_privTexPoolLock);
            if (!_privTexPoolClosed && [self drainPendingPrivTexFreesLocked:droppedSlabs]) {
                scheduleTrim = true;
            }
        }
        [self releasePrivTexSlabsAsync:droppedSlabs];
    }
    if (scheduleTrim) {
        [self scheduleIdlePoolTrim];
    }
    [self commandBufferDidComplete];
}

- (void)commandBufferDidComplete {
    const uint32_t prev = _inFlightCommandBuffers.fetch_sub(1u, std::memory_order_acq_rel);
    if (prev != 1u) {
        return;
    }
    const uint32_t pressure = [self vramPressureTier];
    const size_t idleCap = nvmtlIdleBar1TransientCap(_staticBar1, _bar1WcRingCap, pressure);
    const size_t steadyBar1Cap = (_staticBar1 || pressure >= 2u) ? 0u : kIdleBar1Bytes;
    const size_t maxKeepSlab = _staticBar1 ? kIdleStaticBar1Bytes : (2u * kTransientBar1SlabBytes);
    NSMutableArray<NVMTLBuffer *> *evicted = nil;
    bool hasIdleBar1 = false;
    {
        std::lock_guard<std::mutex> lock(_transientPoolLock);
        if (_inFlightCommandBuffers.load(std::memory_order_acquire)) {
            return;
        }
        _transientLastUsedNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (_freeBar1TransientBytes > idleCap) {
            size_t kept = 0u;
            for (NSUInteger i = _freeTransientSlabs.count; i > 0u; --i) {
                NVMTLBuffer *slab = _freeTransientSlabs[i - 1u];
                if (slab.isBar1Vram) {
                    if (slab.length <= maxKeepSlab && kept + slab.length <= idleCap) {
                        kept += slab.length;
                        continue;
                    }
                    if (!evicted) {
                        evicted = [[NSMutableArray alloc] initWithCapacity:_freeTransientSlabs.count];
                    }
                    [evicted addObject:slab];
                    [_freeTransientSlabs removeObjectAtIndex:i - 1u];
                }
            }
            _freeBar1TransientBytes = kept;
        }
        hasIdleBar1 = (_freeBar1TransientBytes > steadyBar1Cap) || (_freeTransientBytes > 0u);
    }
    if (evicted) {
        [self releaseObjectsAsync:evicted];
    }
    if (hasIdleBar1) {
        [self scheduleIdlePoolTrim];
    }
}

- (nullable id)compiler {
    return _compiler;
}

- (NVMTLIndirectArgumentBufferCapabilities)indirectArgumentBufferCapabilities {
    NVMTLIndirectArgumentBufferCapabilities caps {1u, 1u, 1u, 0u};
    return caps;
}

- (nullable id)indirectArgumentBufferDecodingData {
    return _indirectArgumentBufferDecodingData;
}

- (void)setIndirectArgumentBufferDecodingData:(nullable id)data {
    _indirectArgumentBufferDecodingData = data;
}

- (nullable id)newIndirectArgumentBufferLayoutWithStructType:(MTLStructType *)structType {
    return [[NVMTLIndirectArgumentBufferLayout alloc] initWithStructType:structType device:self];
}

- (nullable id<MTLArgumentEncoder>)newArgumentEncoderWithLayout:(id)layout {
    if (!layout || ![layout isKindOfClass:[NVMTLIndirectArgumentBufferLayout class]]) {
        return nil;
    }
    return static_cast<id<MTLArgumentEncoder>>([[NVMTLArgumentEncoder alloc]
        initWithDevice:self
                layout:static_cast<NVMTLIndirectArgumentBufferLayout *>(layout)]);
}

- (nullable id<MTLArgumentEncoder>)newIndirectArgumentEncoderWithLayout:(id)layout {
    return [self newArgumentEncoderWithLayout:layout];
}

- (nullable id<MTLArgumentEncoder>)newArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor *> *)arguments {
    if ([MTLIOAccelDevice instancesRespondToSelector:_cmd]) {
        id<MTLArgumentEncoder> enc = [super newArgumentEncoderWithArguments:arguments];
        if (enc) {
            return enc;
        }
    }
    return static_cast<id<MTLArgumentEncoder>>([[NVMTLArgumentEncoder alloc] initWithDevice:self arguments:arguments]);
}

- (NSString *)name {
    return _deviceName;
}
- (NSString *)vendorName {
    return @"NVIDIA";
}
- (NSString *)familyName {
    return _familyName;
}
- (NSString *)productName {
    return _deviceName;
}
- (nullable id)architecture {
    return _architecture;
}
- (nullable id)targetDeviceArchitecture {
    return _targetDeviceArchitecture;
}
- (unsigned long long)featureProfile {
    installDebugResidencySetCompatIfLoaded();
    return 10002ull;
}
- (BOOL)metalAssertionsEnabled {
    return _metalAssertionsEnabled;
}
- (void)setMetalAssertionsEnabled:(BOOL)enabled {
    _metalAssertionsEnabled = enabled;
}
- (void)terminateDevice {
}
- (BOOL)supportsDynamicLibraries {
    return YES;
}
- (BOOL)supportsRenderDynamicLibraries {
    return YES;
}
- (BOOL)supportsMeshRenderDynamicLibraries {
    return YES;
}
- (BOOL)supportsFunctionPointers {
    return YES;
}
- (BOOL)supportsFunctionPointersFromRender {
    return YES;
}
- (BOOL)supportsFunctionPointersFromMesh {
    return YES;
}
- (BOOL)supportsCMPIndirectCommandBuffers {
    return YES;
}
- (BOOL)supportsGFXIndirectCommandBuffers {
    return YES;
}
- (BOOL)supportsMeshShaders {
    return YES;
}
- (BOOL)requiresMeshShaderEmulation {
    return NO;
}
- (BOOL)supportsCountingOcclusionQuery {
    return YES;
}
- (BOOL)supportsTessellation {
    return NO;
}
- (BOOL)supportsIndirectTessellation {
    return NO;
}
- (BOOL)supportsRaytracing {
    return NO;
}
- (BOOL)supportsRayTracingTraversalMetrics {
    return NO;
}
- (BOOL)supportsRayTracingBuffersFromTables {
    return NO;
}
- (BOOL)supportsRayTracingCurves {
    return NO;
}
- (BOOL)supportsRayTracingExtendedVertexFormats {
    return NO;
}
- (BOOL)supportsRayTracingGPUTableUpdateBuffers {
    return NO;
}
- (BOOL)supportsRayTracingICBs {
    return NO;
}
- (BOOL)supportsRayTracingIndirectInstanceAccelerationStructureBuild {
    return NO;
}
- (BOOL)supportsRayTracingMultiLevelInstancing {
    return NO;
}
- (BOOL)supportsRayTracingPerPrimitiveData {
    return NO;
}
- (BOOL)supportsHeapAccelerationStructureAllocation {
    return NO;
}
- (BOOL)supportsPrimitiveMotionBlur {
    return NO;
}
- (BOOL)supportsPlacementSparse {
    return NO;
}
- (BOOL)supportsStatefulDynamicLibraries {
    return NO;
}
- (BOOL)supportsPerformanceStateAssertion {
    return NO;
}
- (BOOL)supportsSharedTextureHandles {
    return NO;
}
- (BOOL)supportsDynamicAttributeStride {
    return YES;
}
- (BOOL)supportsCustomBorderColor {
    return YES;
}
- (BOOL)supportsSamplerAddressModeClampToHalfBorder {
    return NO;
}
- (BOOL)supportsPrimitiveType:(MTLPrimitiveType)primitiveType {
    const NSUInteger pt = static_cast<NSUInteger>(primitiveType);
    return (pt <= 4u || pt == 6u) ? YES : NO;
}
- (BOOL)supportsMSAAStencilResolve {
    return NO;
}
- (BOOL)supportsMSAAStencilResolveFilter {
    return NO;
}
- (BOOL)supportsStencilFeedback {
    return NO;
}
- (BOOL)supportsProgrammableBlending {
    return NO;
}
- (BOOL)supportsRasterOrderGroups {
    return NO;
}
- (BOOL)supportsBinaryArchives {
    return YES;
}
- (BOOL)supportsPipelineLibraries {
    return YES;
}
- (BOOL)supportsBufferlessClientStorageTexture {
    return NO;
}
- (BOOL)supportsCommandBufferJump {
    return NO;
}
- (BOOL)supportsGPUStatistics {
    return NO;
}
- (BOOL)supportsGlobalVariableBindingInDylibs {
    return NO;
}
- (BOOL)supportsGlobalVariableRelocation {
    return NO;
}
- (BOOL)supportsGlobalVariableRelocationCompute {
    return NO;
}
- (BOOL)supportsTLS {
    return NO;
}
- (BOOL)supportsNonUniformThreadgroupSize {
    return YES;
}
- (BOOL)supportsSIMDGroup {
    return YES;
}
- (BOOL)supportsSIMDGroupMatrix {
    return _hwInfo.matrix_k != 0u;
}
- (BOOL)supportsSIMDShuffleAndFill {
    return YES;
}
- (BOOL)supportsSIMDReduction {
    return YES;
}
- (BOOL)supportsQuadGroup {
    return YES;
}
- (BOOL)supportsInt64 {
    return YES;
}
- (BOOL)supportsResidencySets {
    if (@available(macOS 15.0, *)) {
        return YES;
    }
    return NO;
}
- (BOOL)supportsMTL4CommandQueue {
    if (@available(macOS 26.0, *)) {
        return YES;
    }
    return NO;
}
- (BOOL)supportsMTL4Compiler {
    if (@available(macOS 26.0, *)) {
        return YES;
    }
    return NO;
}
- (BOOL)supportsMTL4ComputeCommandEncoder {
    if (@available(macOS 26.0, *)) {
        return YES;
    }
    return NO;
}
- (BOOL)supportsMTL4RenderCommandEncoder {
    if (@available(macOS 26.0, *)) {
        return YES;
    }
    return NO;
}
- (BOOL)supportsMTL4CommandAllocator {
    if (@available(macOS 26.0, *)) {
        return YES;
    }
    return NO;
}
- (BOOL)supportsMTL4Counters {
    if (@available(macOS 26.0, *)) {
        return YES;
    }
    return NO;
}
- (BOOL)supportsMTL4PSOSpecialization {
    if (@available(macOS 26.0, *)) {
        return YES;
    }
    return NO;
}
- (BOOL)supportsMTL4LateBoundRenderTargets {
    if (@available(macOS 26.0, *)) {
        return YES;
    }
    return NO;
}
- (BOOL)supportsTensors {
    if (@available(macOS 26.0, *)) {
        return YES;
    }
    return NO;
}
- (BOOL)isLowPower {
    return NO;
}
- (BOOL)isRemovable {
    return NO;
}
- (BOOL)hasUnifiedMemory {
    return NO;
}
- (BOOL)isDepth24Stencil8PixelFormatSupported {
    return YES;
}
- (BOOL)areProgrammableSamplePositionsSupported {
    return YES;
}
- (BOOL)supportsProgrammableSamplePositions {
    return YES;
}
- (BOOL)supportsArgumentBuffersTier2 {
    return YES;
}
- (BOOL)supportsPrimitiveRestartOverride {
    return YES;
}
- (BOOL)supportsUnalignedVertexFetch {
    return YES;
}
- (BOOL)areRasterOrderGroupsSupported {
    return NO;
}
- (BOOL)supports32BitFloatFiltering {
    return YES;
}
- (BOOL)supports32BitMSAA {
    return YES;
}
- (BOOL)supportsBCTextureCompression {
    return YES;
}
- (BOOL)supportsPullModelInterpolation {
    return YES;
}
- (BOOL)supportsShaderBarycentricCoordinates {
    return YES;
}
- (BOOL)supportsQueryTextureLOD {
    return YES;
}
- (BOOL)supportsPublicXR10Formats {
    return NO;
}
- (BOOL)supportsExtendedXR10Formats {
    return NO;
}
- (BOOL)supportsSRGBwrites {
    return YES;
}
- (NSUInteger)gpuCoreCount {
    static const NSUInteger sOverride = []() -> NSUInteger {
        const char *e = getenv("NVMTL_GPU_CORE_COUNT");
        if (e && *e) {
            const long v = strtol(e, nullptr, 10);
            if (v > 0 && v <= 1024) {
                return static_cast<NSUInteger>(v);
            }
        }
        return 0u;
    }();
    if (sOverride != 0u) {
        return sOverride;
    }
    // Turing (SM 75), Ampere (SM 80/86), Ada (SM 89), Hopper (SM 90), and Blackwell (SM 100/120)
    // all have 2 Streaming Multiprocessors per TPC. OpenCL (CL_DEVICE_MAX_COMPUTE_UNITS) and MPS
    // scale concurrency and dispatch partitioning by gpuCoreCount.
    if (_hwInfo.sm >= 75u) {
        return static_cast<NSUInteger>(_hwInfo.tpc_count) * 2u;
    }
    return _hwInfo.tpc_count;
}
- (MTLReadWriteTextureTier)readWriteTextureSupport {
    return MTLReadWriteTextureTier2;
}
- (MTLArgumentBuffersTier)argumentBuffersSupport {
    return MTLArgumentBuffersTier2;
}
- (void)initLimits {
    if ([MTLIOAccelDevice instancesRespondToSelector:_cmd]) {
        [super initLimits];
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarLimitsMaxComputeTgMem >= 0 && _hwInfo.sm != 0u) {
        // MTLAddDevice calls initLimits after initWithAcceleratorPort:, so keep _limits synced here.
        uint8_t *raw = reinterpret_cast<uint8_t *>((__bridge void *)self);
        *reinterpret_cast<uint32_t *>(raw + abi->ivarLimitsMaxComputeTgMem) =
            static_cast<uint32_t>([self maxThreadgroupMemoryLength]);
    }
}

- (NSUInteger)maxThreadgroupMemoryLength {
    return _hwInfo.metal_shared_bytes;
}
- (NSUInteger)maxComputeThreadgroupMemory {
    return [self maxThreadgroupMemoryLength];
}
- (MTLSize)maxThreadsPerThreadgroup {
    return MTLSizeMake(1024u, 1024u, 64u);
}
- (NSUInteger)maxBufferLength {
    NSUInteger superMax = [super maxBufferLength];
    return superMax ? superMax : static_cast<NSUInteger>(1024ull * 1024ull * 1024ull);
}
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format {
    (void)format;
    // NVIDIA Maxwell+/Ada pitch-linear TIC requires 32B pitch & address alignment (matches nil_image_init).
    return 32u;
}
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format {
    (void)format;
    return 16u;
}
- (NSUInteger)linearTextureAlignmentBytes {
    return 32u;
}
- (NSUInteger)deviceLinearTextureAlignmentBytes {
    return 32u;
}
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes {
    return 32u;
}
- (NSUInteger)iosurfaceTextureAlignmentBytes {
    // macOS IOSurfaces default to 16B row alignment; NVMTLResources wraps non-32B-aligned
    // linear IOSurfaces with a block-linear shadow backed by CE pitch DMA (or kernel VRAM tiling).
    return 16u;
}
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes {
    return 16u;
}
- (uint64_t)recommendedMaxWorkingSetSize {
    const uint64_t total = _hwInfo.vram_bytes;
    static constexpr uint64_t kMinReserve = 512ull << 20;
    static constexpr uint64_t kGranularity = 64ull << 20;
    const uint64_t reserve = (total / 4ull > kMinReserve) ? (total / 4ull) : kMinReserve;
    if (total <= reserve) {
        return total / 2ull;
    }
    return (total - reserve) & ~(kGranularity - 1ull);
}

- (BOOL)supportsSampleCount:(NSUInteger)sampleCount {
    return (sampleCount == 1u || sampleCount == 2u || sampleCount == 4u || sampleCount == 8u) ? YES : NO;
}

- (void)getDefaultSamplePositions:(MTLSamplePosition *)positions count:(NSUInteger)count {
    if (!positions || count == 0u) {
        return;
    }
    if (count == 2u) {
        positions[0] = MTLSamplePositionMake(4.0f / 16.0f, 4.0f / 16.0f);
        positions[1] = MTLSamplePositionMake(12.0f / 16.0f, 12.0f / 16.0f);
    } else if (count == 4u) {
        positions[0] = MTLSamplePositionMake(6.0f / 16.0f, 2.0f / 16.0f);
        positions[1] = MTLSamplePositionMake(14.0f / 16.0f, 6.0f / 16.0f);
        positions[2] = MTLSamplePositionMake(2.0f / 16.0f, 10.0f / 16.0f);
        positions[3] = MTLSamplePositionMake(10.0f / 16.0f, 14.0f / 16.0f);
    } else if (count == 8u) {
        positions[0] = MTLSamplePositionMake(9.0f / 16.0f, 5.0f / 16.0f);
        positions[1] = MTLSamplePositionMake(7.0f / 16.0f, 11.0f / 16.0f);
        positions[2] = MTLSamplePositionMake(13.0f / 16.0f, 9.0f / 16.0f);
        positions[3] = MTLSamplePositionMake(5.0f / 16.0f, 3.0f / 16.0f);
        positions[4] = MTLSamplePositionMake(3.0f / 16.0f, 13.0f / 16.0f);
        positions[5] = MTLSamplePositionMake(1.0f / 16.0f, 7.0f / 16.0f);
        positions[6] = MTLSamplePositionMake(11.0f / 16.0f, 15.0f / 16.0f);
        positions[7] = MTLSamplePositionMake(15.0f / 16.0f, 1.0f / 16.0f);
    } else {
        for (NSUInteger i = 0u; i < count; ++i) {
            positions[i] = MTLSamplePositionMake(0.5f, 0.5f);
        }
    }
}

- (NSUInteger)halfFPConfig {
    return 0x7eu;
}
- (NSUInteger)maximumConcurrentCompilationTaskCount {
    static const NSUInteger sMaxTasks = []() -> NSUInteger {
        const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu <= 4) {
            return 4u;
        }
        return (ncpu > 8) ? 8u : static_cast<NSUInteger>(ncpu);
    }();
    return sMaxTasks;
}
- (NSUInteger)singleFPConfig {
    return 0x7eu;
}
- (NSUInteger)doubleFPConfig {
    return 0x7eu;
}

- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    // Preserve exact byte length and 32-byte hardware alignment (matching LDG/STG and NIL pitch/base)
    // so MTLHeap sub-allocations do not inflate past maxAvailableSizeWithAlignment:.
    MTLSizeAndAlign res {length, 32u};
    return res;
}

- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor *)desc {
    MTLSizeAndAlign res {4096u, 256u};
    if (!desc) {
        return res;
    }
    NVMTLTextureDesc td {};
    td.mtl_pixel_format = static_cast<uint64_t>(desc.pixelFormat);
    switch (desc.textureType) {
    case MTLTextureType1D:
    case MTLTextureType1DArray:
    case MTLTextureTypeTextureBuffer:
        td.dim = NVMTL_TEX_DIM_1D;
        break;
    case MTLTextureType3D:
        td.dim = NVMTL_TEX_DIM_3D;
        break;
    default:
        td.dim = NVMTL_TEX_DIM_2D;
        break;
    }
    td.width = static_cast<uint32_t>(desc.width ? desc.width : 1u);
    td.height = static_cast<uint32_t>(desc.height ? desc.height : 1u);
    td.depth = static_cast<uint32_t>(desc.depth ? desc.depth : 1u);
    uint32_t faces = (desc.textureType == MTLTextureTypeCube || desc.textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
    td.array_len = static_cast<uint32_t>((desc.arrayLength ? desc.arrayLength : 1u) * faces);
    td.mip_levels = static_cast<uint32_t>(desc.mipmapLevelCount ? desc.mipmapLevelCount : 1u);
    td.sample_count = static_cast<uint32_t>(desc.sampleCount ? desc.sampleCount : 1u);
    td.linear = false;

    NVMTLTextureLayout layout {};
    if (nvmtl_texture_layout_init(&_hwInfo, &td, &layout) && layout.size_bytes > 0u) {
        NSUInteger align = layout.align_bytes ? static_cast<NSUInteger>(layout.align_bytes) : 256u;
        res.size = static_cast<NSUInteger>(layout.size_bytes);
        res.align = align;
    }
    return res;
}

- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount {
    (void)pixelFormat;
    (void)sampleCount;
    if (textureType == MTLTextureType3D) {
        return MTLSizeMake(32u, 32u, 16u);
    }
    return MTLSizeMake(128u, 128u, 1u);
}

- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount
                          sparsePageSize:(MTLSparsePageSize)sparsePageSize API_AVAILABLE(macos(13.0)) {
    (void)sparsePageSize;
    return [self sparseTileSizeWithTextureType:textureType pixelFormat:pixelFormat sampleCount:sampleCount];
}

- (MTLSize)tileSizeWithSparsePageSize:(NSInteger)sparsePageSize
                          textureType:(MTLTextureType)textureType
                          pixelFormat:(MTLPixelFormat)pixelFormat
                          sampleCount:(NSUInteger)sampleCount {
    (void)sparsePageSize;
    return [self sparseTileSizeWithTextureType:textureType pixelFormat:pixelFormat sampleCount:sampleCount];
}

- (MTLSize)tileSizeWithTextureType:(MTLTextureType)textureType
                       pixelFormat:(MTLPixelFormat)pixelFormat
                       sampleCount:(NSUInteger)sampleCount {
    return [self sparseTileSizeWithTextureType:textureType pixelFormat:pixelFormat sampleCount:sampleCount];
}

- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily {
    installDebugResidencySetCompatIfLoaded();
    switch (static_cast<NSInteger>(gpuFamily)) {
    case MTLGPUFamilyCommon1:
    case MTLGPUFamilyCommon2:
    case MTLGPUFamilyCommon3:
    case 2001: // MTLGPUFamilyMac1
    case MTLGPUFamilyMac2:
    case MTLGPUFamilyMetal3:
        return YES;
    case 5002: // MTLGPUFamilyMetal4
        if (@available(macOS 26.0, *)) {
            return YES;
        }
        return NO;
    default:
        return NO;
    }
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wdeprecated-implementations"
- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet {
    switch (static_cast<NSUInteger>(featureSet)) {
    case 10000: // macOS_GPUFamily1_v1
    case 10001: // macOS_GPUFamily1_v2
    case 10002: // macOS_ReadWriteTextureTier2
    case 10003: // macOS_GPUFamily1_v3
    case 10004: // macOS_GPUFamily1_v4
    case 10005: // macOS_GPUFamily2_v1
        return YES;
    default:
        return NO;
    }
}
#pragma clang diagnostic pop

- (nullable id<MTLCommandQueue>)newCommandQueue {
    return [self newCommandQueueWithMaxCommandBufferCount:64u];
}

- (uint32_t)createdCommandQueueCount {
    return _createdQueueCount.load(std::memory_order_relaxed);
}

- (void)commandQueueDidInit {
    _liveQueueCount.fetch_add(1u, std::memory_order_relaxed);
}

- (void)commandQueueDidDealloc {
    uint32_t cur = _liveQueueCount.load(std::memory_order_relaxed);
    while (cur > 0u && !_liveQueueCount.compare_exchange_weak(cur, cur - 1u, std::memory_order_relaxed)) {
    }
}

- (BOOL)hasSharedFallbackChannel {
    const NVSharedStatusPage *sp = _statusPage;
    if (sp != nullptr) {
        const uint32_t flags = __atomic_load_n(&sp->flags, __ATOMIC_ACQUIRE);
        if ((flags & kNVStatusPageFlagHasFallbackInfo) != 0u) {
            return (flags & kNVStatusPageFlagFallbackChannelActive) != 0u ? YES : NO;
        }
    }
    return (_liveQueueCount.load(std::memory_order_relaxed) > 8u) ? YES : NO;
}

- (nullable id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    NVMTLTensorGemmEnsureInstalled();
    _createdQueueCount.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<id<MTLCommandQueue>>([[NVMTLCommandQueue alloc]
               initWithDevice:self
        maxCommandBufferCount:(maxCommandBufferCount ? maxCommandBufferCount : 64u)]);
}

- (nullable id<MTLCommandQueue>)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor *)descriptor
    API_AVAILABLE(macos(15.0)) {
    NVMTLTensorGemmEnsureInstalled();
    _createdQueueCount.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<id<MTLCommandQueue>>([[NVMTLCommandQueue alloc] initWithDevice:self descriptor:descriptor]);
}

- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    return [self newOwnedBufferWithLength:length options:options bytes:nullptr];
}

- (nullable id<MTLBuffer>)newBufferWithBytes:(const void *)pointer
                                      length:(NSUInteger)length
                                     options:(MTLResourceOptions)options {
    return [self newOwnedBufferWithLength:length options:options bytes:pointer];
}

- (BOOL)enqueueAsyncZeroForPrivSlab:(NVMTLPrivatePoolSlab *)slab bytes:(NSUInteger)bytesToZero {
    if (!slab || !slab->heap || bytesToZero == 0u) {
        return NO;
    }
    NVMTLBuffer *fullBuf = [slab->heap newPooledBufferAtOffset:0u
                                                        length:bytesToZero
                                                       options:MTLResourceStorageModePrivate
                                                          slab:nil];
    if (!fullBuf) {
        return NO;
    }
    id<MTLCommandBuffer> cb = nil;
    {
        std::lock_guard<std::mutex> uploadLock(_shaderUploadLock);
        if (!_shaderUploadQueue) {
            _shaderUploadQueue = [[NVMTLCommandQueue alloc] initAsyncCopyQueueWithDevice:self maxCommandBufferCount:64u];
            if (!_shaderUploadQueue) {
                return NO;
            }
        }
        cb = [_shaderUploadQueue commandBuffer];
        id<MTLBlitCommandEncoder> blit = cb ? [cb blitCommandEncoder] : nil;
        if (!cb || !blit) {
            return NO;
        }
        [blit fillBuffer:static_cast<id<MTLBuffer>>(fullBuf) range:NSMakeRange(0u, bytesToZero) value:0u];
        [blit endEncoding];
        __weak NVMTLDevice *weakSelf = self;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> doneCb) {
            NVMTLDevice *strongDev = weakSelf;
            if (!strongDev) {
                return;
            }
            const bool ok = (doneCb.status == MTLCommandBufferStatusCompleted && !doneCb.error);
            bool scheduleTrim = false;
            {
                std::lock_guard<std::mutex> lock(strongDev->_bufPoolLock[2]);
                slab->zeroing = false;
                const uint32_t tier = nvmtlVramTier(strongDev->_hwInfo.vram_bytes);
                const uint32_t pressure = [strongDev vramPressureTier];
                const NSUInteger maxWarmReady = (pressure >= 2u) ? 0u : ((pressure >= 1u) ? 1u : ((tier >= 3u) ? 2u : 1u));
                if (ok && !strongDev->_privPoolClosed && strongDev->_readyPrivSlabs &&
                    strongDev->_readyPrivSlabs.count < maxWarmReady) {
                    slab->cursor = 0u;
                    slab->retired = false;
                    slab->idleSinceNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    [strongDev->_readyPrivSlabs addObject:slab];
                    scheduleTrim = true;
                } else {
                    slab->retired = false;
                    if (strongDev->_privPoolSlabCount > 0u) {
                        strongDev->_privPoolSlabCount--;
                    }
                }
            }
            if (scheduleTrim) {
                [strongDev scheduleIdlePoolTrim];
            }
        }];
        [cb commit];
    }
    return YES;
}

- (void)privatePoolSlabDidDrain:(NVMTLPrivatePoolSlab *)slab {
    if (!slab) {
        return;
    }
    NSUInteger bytesToZero = 0u;
    bool dropSlab = false;
    bool scheduleTrim = false;
    {
        std::lock_guard<std::mutex> lock(_bufPoolLock[2]);
        if (slab->liveCount.load(std::memory_order_acquire) != 0u) {
            return;
        }
        if (!slab->retired) {
            if (slab == _activePrivSlab && !_privPoolClosed) {
                slab->idleSinceNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                scheduleTrim = true;
            }
        } else if (!slab->zeroing) {
            const uint32_t tier = nvmtlVramTier(_hwInfo.vram_bytes);
            const uint32_t pressure = [self vramPressureTier];
            const NSUInteger maxWarmReady = (pressure >= 2u) ? 0u : ((pressure >= 1u) ? 1u : ((tier >= 3u) ? 2u : 1u));
            if (_privPoolClosed || !_readyPrivSlabs || _readyPrivSlabs.count >= maxWarmReady) {
                // Clear retired so a concurrent retire/drain observer cannot double-decrement _privPoolSlabCount.
                slab->retired = false;
                if (_privPoolSlabCount > 0u) {
                    _privPoolSlabCount--;
                }
                dropSlab = true;
            } else {
                bytesToZero = slab->cursor;
                if (bytesToZero == 0u) {
                    slab->retired = false;
                    slab->idleSinceNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    [_readyPrivSlabs addObject:slab];
                    scheduleTrim = true;
                } else {
                    slab->zeroing = true;
                }
            }
        }
    }
    if (scheduleTrim) {
        [self scheduleIdlePoolTrim];
    }
    if (dropSlab) {
        NSMutableArray *batch = [[NSMutableArray alloc] initWithObjects:slab, nil];
        [self releaseObjectsAsync:batch];
        return;
    }
    if (bytesToZero == 0u) {
        return;
    }
    __weak NVMTLDevice *weakSelf = self;
    dispatch_async(_privPoolZeroQueue, ^{
        NVMTLDevice *strongDev = weakSelf;
        if (!strongDev) {
            return;
        }
        if (![strongDev enqueueAsyncZeroForPrivSlab:slab bytes:bytesToZero]) {
            std::lock_guard<std::mutex> lock(strongDev->_bufPoolLock[2]);
            slab->zeroing = false;
            slab->retired = false;
            if (strongDev->_privPoolSlabCount > 0u) {
                strongDev->_privPoolSlabCount--;
            }
        }
    });
}

- (nullable id<MTLBuffer>)tryAllocPooledPrivateBufferWithLength:(NSUInteger)length
                                                        options:(MTLResourceOptions)options {
    const uint32_t vramTier = nvmtlVramTier(_hwInfo.vram_bytes);
    const bool smallVram = (vramTier == 0u);
    const NSUInteger maxPrivPoolBufBytes = smallVram ? (4u * 1024u * 1024u) : (16u * 1024u * 1024u);
    if (_privBufPoolDisabled || length == 0u || length > maxPrivPoolBufBytes) {
        return nil;
    }
    if (_privSmallAllocCount.fetch_add(1u, std::memory_order_relaxed) < 8u) {
        return nil;
    }
    const NSUInteger alignedSize = (length + 255u) & ~static_cast<NSUInteger>(255u);
    if (alignedSize < length) {
        return nil;
    }
    static constexpr uint32_t kMaxPrivBufSlabs[4] = {3u, 4u, 5u, 6u};
    const uint32_t maxPrivPoolSlabs = kMaxPrivBufSlabs[vramTier];
    const uint32_t pressure = [self vramPressureTier];

    NVMTLPrivatePoolSlab *slab = nil;
    NVMTLPrivatePoolSlab *retiredToDrain = nil;
    NSUInteger offset = 0u;
    bool needNewSlab = false;
    uint32_t newSlabIdx = 0u;
    {
        std::lock_guard<std::mutex> lock(_bufPoolLock[2]);
        if (_activePrivSlab && _activePrivSlab->cursor + alignedSize > _activePrivSlab->capacity) {
            _activePrivSlab->retired = true;
            if (_activePrivSlab->liveCount.load(std::memory_order_acquire) == 0u) {
                retiredToDrain = _activePrivSlab;
            }
            _activePrivSlab = nil;
        }
        if (!_activePrivSlab) {
            if (_readyPrivSlabs.count > 0u) {
                _activePrivSlab = _readyPrivSlabs.lastObject;
                [_readyPrivSlabs removeLastObject];
            } else if (!_privPoolClosed && pressure < 2u && _privPoolSlabCount < maxPrivPoolSlabs) {
                newSlabIdx = _privPoolSlabCount;
                _privPoolSlabCount++;
                needNewSlab = true;
            }
        }
        if (!needNewSlab && _activePrivSlab && _activePrivSlab->cursor + alignedSize <= _activePrivSlab->capacity) {
            slab = _activePrivSlab;
            offset = slab->cursor;
            slab->cursor += alignedSize;
            slab->idleSinceNs = 0u;
            slab->liveCount.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    if (retiredToDrain) {
        [self privatePoolSlabDidDrain:retiredToDrain];
        retiredToDrain = nil;
    }
    if (needNewSlab) {
        NSUInteger slabSize = (8u * 1024u * 1024u);
        if (vramTier == 0u) {
            slabSize = (newSlabIdx == 0u) ? (8u << 20) : (16u << 20);
        } else if (vramTier == 1u) {
            slabSize = (newSlabIdx == 0u) ? (8u << 20)
                                          : ((newSlabIdx == 1u) ? (16u << 20)
                                                                : ((newSlabIdx == 2u) ? (32u << 20) : (64u << 20)));
        } else {
            slabSize = (newSlabIdx == 0u) ? (8u << 20) : ((newSlabIdx == 1u) ? (32u << 20) : (64u << 20));
        }
        if (slabSize < alignedSize) {
            slabSize = alignUp(alignedSize, 2u * 1024u * 1024u);
        }
        MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
        hd.type = MTLHeapTypePlacement;
        hd.size = slabSize;
        hd.storageMode = MTLStorageModePrivate;
        hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
        // Fresh Private NVMTLHeap is marked for kernel VRAM zero-fill (0x08) on first prepare,
        // so all virgin bump-allocated slices [0..slabSize) are strictly zero-initialized.
        NVMTLHeap *newHeap = [[NVMTLHeap alloc] initWithDevice:self descriptor:hd];
        NVMTLPrivatePoolSlab *fresh = nil;
        if (newHeap) {
            fresh = [[NVMTLPrivatePoolSlab alloc] init];
            fresh->heap = newHeap;
            fresh->capacity = static_cast<NSUInteger>([newHeap size]);
            fresh->cursor = 0u;
            fresh->liveCount.store(0u, std::memory_order_relaxed);
            fresh->retired = false;
            fresh->zeroing = false;
            fresh->idleSinceNs = 0u;
        }
        {
            std::lock_guard<std::mutex> lock(_bufPoolLock[2]);
            if (!fresh || _privPoolClosed || !_readyPrivSlabs) {
                if (_privPoolSlabCount > 0u) {
                    _privPoolSlabCount--;
                }
            } else if (!_activePrivSlab) {
                _activePrivSlab = fresh;
            } else {
                [_readyPrivSlabs addObject:fresh];
            }
            if (_activePrivSlab && _activePrivSlab->cursor + alignedSize <= _activePrivSlab->capacity) {
                slab = _activePrivSlab;
                offset = slab->cursor;
                slab->cursor += alignedSize;
                slab->liveCount.fetch_add(1u, std::memory_order_relaxed);
            }
        }
    }
    if (!slab) {
        return nil;
    }
    NVMTLBuffer *buf = [slab->heap newPooledBufferAtOffset:offset length:length options:options slab:slab];
    if (!buf) {
        if (slab->liveCount.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            [self privatePoolSlabDidDrain:slab];
        }
        return nil;
    }
    return static_cast<id<MTLBuffer>>(buf);
}

- (nullable id<MTLBuffer>)tryAllocPooledBufferWithLength:(NSUInteger)length
                                                 options:(MTLResourceOptions)options
                                                   bytes:(nullable const void *)pointer {
    if (_bufPoolDisabled || length == 0u) {
        return nil;
    }
    const MTLStorageMode sm =
        static_cast<MTLStorageMode>((options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift);
    if (sm == MTLStorageModePrivate) {
        return pointer ? nil : [self tryAllocPooledPrivateBufferWithLength:length options:options];
    }
    const MTLHazardTrackingMode hm = static_cast<MTLHazardTrackingMode>(
        (options & MTLResourceHazardTrackingModeMask) >> MTLResourceHazardTrackingModeShift);
    if (hm == MTLHazardTrackingModeUntracked) {
        return nil;
    }
    int bucket = -1;
    NSUInteger maxLen = 0u;
    MTLResourceOptions heapOpts = 0u;
    if (sm == MTLStorageModeShared) {
        const MTLCPUCacheMode cm =
            static_cast<MTLCPUCacheMode>((options & MTLResourceCPUCacheModeMask) >> MTLResourceCPUCacheModeShift);
        bucket = (cm == MTLCPUCacheModeWriteCombined) ? 1 : 0;
        // Virgin heap pages skip CPU memset; cap zero-init Shared pooling at 128 KiB and
        // initial-bytes Shared pooling at 1 MiB.
        maxLen = pointer ? (1024u * 1024u) : (128u * 1024u);
        heapOpts = MTLResourceStorageModeShared |
                   (static_cast<MTLResourceOptions>(cm) << MTLResourceCPUCacheModeShift) |
                   MTLResourceHazardTrackingModeTracked;
    } else {
        return nil;
    }
    if (length > maxLen) {
        return nil;
    }

    NVMTLBuffer *buf = nil;
    NSUInteger zeroBytes = length;
    {
        std::lock_guard<std::mutex> lock(_bufPoolLock[bucket]);
        NSMutableArray<NVMTLHeap *> *heaps = _bufPoolHeaps[bucket];
        for (NVMTLHeap *h in heaps) {
            buf = [h newPooledBufferWithLength:length options:options zeroBytes:&zeroBytes];
            if (buf) {
                break;
            }
        }
        static constexpr NSUInteger kMaxPoolHeaps = 4u;
        if (!buf && heaps.count < kMaxPoolHeaps) {
            static constexpr NSUInteger kHeapSizes[kMaxPoolHeaps] = {
                4u * 1024u * 1024u,
                16u * 1024u * 1024u,
                32u * 1024u * 1024u,
                32u * 1024u * 1024u,
            };
            MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
            hd.type = MTLHeapTypeAutomatic;
            hd.size = kHeapSizes[heaps.count];
            hd.storageMode = sm;
            hd.cpuCacheMode = static_cast<MTLCPUCacheMode>(
                (heapOpts & MTLResourceCPUCacheModeMask) >> MTLResourceCPUCacheModeShift);
            hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
            NVMTLHeap *newHeap = [[NVMTLHeap alloc] initWithDevice:self descriptor:hd];
            if (newHeap) {
                [heaps addObject:newHeap];
                buf = [newHeap newPooledBufferWithLength:length options:options zeroBytes:&zeroBytes];
            }
        }
    }
    if (!buf) {
        return nil;
    }
    if (sm == MTLStorageModeShared) {
        if (pointer) {
            void *dst = [buf contents];
            if (!dst) {
                return nil;
            }
            memcpy(dst, pointer, length);
        } else if (zeroBytes > 0u) {
            void *dst = [buf contents];
            if (!dst) {
                return nil;
            }
            memset(dst, 0, zeroBytes);
        }
    }
    return static_cast<id<MTLBuffer>>(buf);
}

- (nullable id<MTLBuffer>)newOwnedBufferWithLength:(NSUInteger)length
                                           options:(MTLResourceOptions)options
                                             bytes:(nullable const void *)pointer {
    if (id<MTLBuffer> pooled = [self tryAllocPooledBufferWithLength:length options:options bytes:pointer]) {
        return pooled;
    }
    return static_cast<id<MTLBuffer>>([[NVMTLBuffer alloc] initWithDevice:self
                                                                   length:length
                                                                  options:options
                                                                    bytes:pointer
                                                                   noCopy:NO
                                                              deallocator:nil]);
}

- (nullable id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer
                                            length:(NSUInteger)length
                                           options:(MTLResourceOptions)options
                                       deallocator:(nullable void (^)(void *, NSUInteger))deallocator {
    return static_cast<id<MTLBuffer>>([[NVMTLBuffer alloc] initWithDevice:self
                                                                   length:length
                                                                  options:options
                                                                    bytes:pointer
                                                                   noCopy:YES
                                                              deallocator:deallocator]);
}

- (nullable id<MTLBuffer>)newBufferWithDescriptor:(MTLBufferDescriptor *)descriptor {
    if (!descriptor || (descriptor.resourceOptions & MTLResourceStorageModeMask) == MTLResourceStorageModeMemoryless) {
        return nil;
    }
    if (descriptor.iosurface) {
        return [self newBufferWithIOSurface:descriptor.iosurface];
    }
    if (!descriptor.noCopy && !descriptor.deallocator) {
        return [self newOwnedBufferWithLength:descriptor.length
                                      options:descriptor.resourceOptions
                                        bytes:descriptor.contents];
    }
    return static_cast<id<MTLBuffer>>([[NVMTLBuffer alloc] initWithDevice:self
                                                                   length:descriptor.length
                                                                  options:descriptor.resourceOptions
                                                                    bytes:descriptor.contents
                                                                   noCopy:descriptor.noCopy
                                                              deallocator:descriptor.deallocator]);
}

- (nullable id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)iosurface {
    return static_cast<id<MTLBuffer>>([[NVMTLBuffer alloc] initWithDevice:self iosurface:iosurface]);
}

static void privTexFreeRangeInsert(std::vector<std::pair<NSUInteger, NSUInteger>> &ranges,
                                   NSUInteger offset,
                                   NSUInteger size) {
    if (size == 0u) {
        return;
    }
    auto it = ranges.begin();
    while (it != ranges.end() && it->first < offset) {
        ++it;
    }
    it = ranges.insert(it, {offset, size});
    if (it != ranges.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second == it->first) {
            prev->second += it->second;
            it = ranges.erase(it);
            --it;
        }
    }
    auto next = std::next(it);
    if (next != ranges.end() && it->first + it->second == next->first) {
        it->second += next->second;
        ranges.erase(next);
    }
}

static bool privTexAllocBestFit(NVMTLPrivTexPoolSlab *slab, NSUInteger size, NSUInteger align, NSUInteger *outOffset) {
    const NSUInteger effAlign = (align > 256u) ? align : 256u;
    if ((effAlign & (effAlign - 1u)) != 0u) {
        return false;
    }
    size_t bestIdx = SIZE_MAX;
    NSUInteger bestLen = NSUIntegerMax;
    NSUInteger bestOff = 0u;
    for (size_t i = 0u; i < slab->freeRanges.size(); ++i) {
        const NSUInteger rStart = slab->freeRanges[i].first;
        const NSUInteger rLen = slab->freeRanges[i].second;
        if (rLen < size || rLen >= bestLen || rStart > NSUIntegerMax - (effAlign - 1u)) {
            continue;
        }
        const NSUInteger aOff = (rStart + effAlign - 1u) & ~(effAlign - 1u);
        if (aOff - rStart > rLen || (rLen - (aOff - rStart)) < size) {
            continue;
        }
        bestIdx = i;
        bestLen = rLen;
        bestOff = aOff;
        if (rLen == size) {
            break;
        }
    }
    if (bestIdx == SIZE_MAX) {
        return false;
    }
    const NSUInteger rStart = slab->freeRanges[bestIdx].first;
    const NSUInteger rEnd = rStart + slab->freeRanges[bestIdx].second;
    const NSUInteger prefix = bestOff - rStart;
    const NSUInteger suffix = rEnd - (bestOff + size);
    if (prefix > 0u && suffix > 0u) {
        slab->freeRanges[bestIdx] = {rStart, prefix};
        slab->freeRanges.insert(slab->freeRanges.begin() + static_cast<ptrdiff_t>(bestIdx + 1u),
                                {bestOff + size, suffix});
    } else if (prefix > 0u) {
        slab->freeRanges[bestIdx] = {rStart, prefix};
    } else if (suffix > 0u) {
        slab->freeRanges[bestIdx] = {bestOff + size, suffix};
    } else {
        slab->freeRanges.erase(slab->freeRanges.begin() + static_cast<ptrdiff_t>(bestIdx));
    }
    slab->liveCount++;
    slab->idleSinceNs = 0u;
    *outOffset = bestOff;
    return true;
}

- (BOOL)trimEmptyPrivTexSlabsLocked:(std::vector<NVMTLPrivTexPoolSlab *> &)droppedOut {
    if (!_privTexPoolSlabs || _privTexPoolSlabs.count == 0u) {
        return NO;
    }
    const uint32_t tier = nvmtlVramTier(_hwInfo.vram_bytes);
    const uint32_t pressure = [self vramPressureTier];
    const NSUInteger maxWarmEmpty = (pressure >= 2u) ? 0u : ((pressure >= 1u) ? 1u : ((tier >= 3u) ? 3u : 2u));
    std::vector<NSUInteger> emptyIdx;
    emptyIdx.reserve(_privTexPoolSlabs.count);
    for (NSUInteger i = 0u; i < _privTexPoolSlabs.count; ++i) {
        NVMTLPrivTexPoolSlab *s = _privTexPoolSlabs[i];
        if (s->liveCount == 0u && s->freeRanges.size() == 1u && s->freeRanges[0].first == 0u &&
            s->freeRanges[0].second == s->capacity) {
            emptyIdx.push_back(i);
        }
    }
    if (emptyIdx.size() <= maxWarmEmpty) {
        return !emptyIdx.empty();
    }
    // Keep the smallest empty slabs so idle background apps do not retain 64 MiB slabs.
    std::sort(emptyIdx.begin(), emptyIdx.end(), [&](NSUInteger a, NSUInteger b) {
        return _privTexPoolSlabs[a]->capacity < _privTexPoolSlabs[b]->capacity;
    });
    std::vector<NSUInteger> toDrop(emptyIdx.begin() + static_cast<ptrdiff_t>(maxWarmEmpty), emptyIdx.end());
    std::sort(toDrop.begin(), toDrop.end(), std::greater<NSUInteger>());
    for (NSUInteger idx : toDrop) {
        droppedOut.push_back(_privTexPoolSlabs[idx]);
        [_privTexPoolSlabs removeObjectAtIndex:idx];
        if (_privTexPoolSlabCount > 0u) {
            _privTexPoolSlabCount--;
        }
    }
    return maxWarmEmpty > 0u;
}

- (BOOL)drainPendingPrivTexFreesLocked:(std::vector<NVMTLPrivTexPoolSlab *> &)droppedOut {
    const uint64_t retired = _cbRetiredSeq.load(std::memory_order_seq_cst);
    bool releasedAny = false;
    uint64_t nowNs = 0u;
    while (!_pendingPrivTexFrees.empty() && _pendingPrivTexFrees.front().retireSeq <= retired) {
        NVMTLQueuedPrivTexFree entry = _pendingPrivTexFrees.front();
        _pendingPrivTexFrees.pop_front();
        if (entry.slab) {
            privTexFreeRangeInsert(entry.slab->freeRanges, entry.offset, entry.size);
            if (entry.slab->liveCount > 0u) {
                entry.slab->liveCount--;
            }
            if (entry.slab->liveCount == 0u && entry.slab->freeRanges.size() == 1u &&
                entry.slab->freeRanges[0].first == 0u && entry.slab->freeRanges[0].second == entry.slab->capacity) {
                if (nowNs == 0u) {
                    nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                }
                entry.slab->idleSinceNs = nowNs;
            }
            releasedAny = true;
        }
    }
    _pendingPrivTexFreeCount.store(static_cast<uint32_t>(_pendingPrivTexFrees.size()), std::memory_order_seq_cst);
    if (releasedAny) {
        return [self trimEmptyPrivTexSlabsLocked:droppedOut];
    }
    return NO;
}

- (void)releasePooledPrivateTextureSlab:(NVMTLPrivTexPoolSlab *)slab
                                 offset:(NSUInteger)offset
                                   size:(NSUInteger)size
                             retiredNow:(BOOL)retiredNow {
    if (!slab || size == 0u) {
        return;
    }
    const uint64_t retireSeq = retiredNow ? 0ull : _cbSubmitSeq.load(std::memory_order_seq_cst);
    std::vector<NVMTLPrivTexPoolSlab *> droppedSlabs;
    bool hasIdle = false;
    {
        std::lock_guard<std::mutex> lock(_privTexPoolLock);
        if (_privTexPoolClosed) {
            return;
        }
        if (retiredNow) {
            privTexFreeRangeInsert(slab->freeRanges, offset, size);
            if (slab->liveCount > 0u) {
                slab->liveCount--;
            }
            if (slab->liveCount == 0u && slab->freeRanges.size() == 1u &&
                slab->freeRanges[0].first == 0u && slab->freeRanges[0].second == slab->capacity) {
                slab->idleSinceNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            }
            hasIdle = [self trimEmptyPrivTexSlabsLocked:droppedSlabs];
        } else {
            _pendingPrivTexFrees.push_back({retireSeq, slab, offset, size});
            _pendingPrivTexFreeCount.store(static_cast<uint32_t>(_pendingPrivTexFrees.size()), std::memory_order_seq_cst);
            hasIdle = [self drainPendingPrivTexFreesLocked:droppedSlabs];
        }
    }
    [self releasePrivTexSlabsAsync:droppedSlabs];
    if (hasIdle) {
        [self scheduleIdlePoolTrim];
    }
}

- (nullable id<MTLTexture>)tryAllocPooledPrivateTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    if (_privTexPoolDisabled || !descriptor || descriptor.storageMode != MTLStorageModePrivate) {
        return nil;
    }
    NSUInteger rawSize = 0u;
    NSUInteger align = 256u;
    if (![NVMTLTexture isDescriptorEligibleForPrivatePool:descriptor device:self outSize:&rawSize outAlign:&align]) {
        return nil;
    }
    if (_privTexAllocCount.fetch_add(1u, std::memory_order_relaxed) < 4u) {
        return nil;
    }
    const NSUInteger poolSize = (rawSize + 255u) & ~static_cast<NSUInteger>(255u);
    if (poolSize < rawSize) {
        return nil;
    }
    const uint32_t vramTier = nvmtlVramTier(_hwInfo.vram_bytes);
    const bool smallVram = (vramTier == 0u);
    static constexpr uint32_t kMaxPrivTexSlabs[4] = {3u, 4u, 5u, 6u};
    const uint32_t maxSlabs = kMaxPrivTexSlabs[vramTier];
    const uint32_t pressure = [self vramPressureTier];

    NVMTLPrivTexPoolSlab *chosen = nil;
    NSUInteger offset = 0u;
    bool needNewSlab = false;
    uint32_t newSlabIdx = 0u;
    bool hasIdle = false;
    std::vector<NVMTLPrivTexPoolSlab *> droppedSlabs;
    {
        std::lock_guard<std::mutex> lock(_privTexPoolLock);
        if (_privTexPoolClosed || !_privTexPoolSlabs) {
            return nil;
        }
        if (_pendingPrivTexFreeCount.load(std::memory_order_relaxed) != 0u) {
            hasIdle = [self drainPendingPrivTexFreesLocked:droppedSlabs];
        }
        for (NVMTLPrivTexPoolSlab *s in _privTexPoolSlabs) {
            if (privTexAllocBestFit(s, poolSize, align, &offset)) {
                chosen = s;
                break;
            }
        }
        if (!chosen && pressure < 2u && _privTexPoolSlabCount < maxSlabs) {
            newSlabIdx = _privTexPoolSlabCount++;
            needNewSlab = true;
        }
    }
    [self releasePrivTexSlabsAsync:droppedSlabs];
    if (hasIdle) {
        [self scheduleIdlePoolTrim];
    }

    if (needNewSlab) {
        NSUInteger slabBytes = (newSlabIdx == 0u)
                                   ? (16u * 1024u * 1024u)
                                   : ((newSlabIdx == 1u || smallVram) ? (32u * 1024u * 1024u) : (64u * 1024u * 1024u));
        if (!smallVram && poolSize > (16u * 1024u * 1024u) && slabBytes < (64u * 1024u * 1024u)) {
            slabBytes = 64u * 1024u * 1024u;
        }
        if (slabBytes < poolSize) {
            slabBytes = alignUp(poolSize, 2u * 1024u * 1024u);
        }
        MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
        hd.type = MTLHeapTypePlacement;
        hd.size = slabBytes;
        hd.storageMode = MTLStorageModePrivate;
        hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
        NVMTLHeap *newHeap = [[NVMTLHeap alloc] initWithDevice:self descriptor:hd];
        NVMTLPrivTexPoolSlab *fresh = nil;
        if (newHeap && [newHeap size] >= poolSize) {
            fresh = [[NVMTLPrivTexPoolSlab alloc] init];
            fresh->heap = newHeap;
            fresh->capacity = static_cast<NSUInteger>([newHeap size]);
            fresh->freeRanges.push_back({0u, fresh->capacity});
            fresh->liveCount = 0u;
            fresh->idleSinceNs = 0u;
        }
        std::lock_guard<std::mutex> lock(_privTexPoolLock);
        if (!fresh || _privTexPoolClosed || !_privTexPoolSlabs) {
            if (_privTexPoolSlabCount > 0u) {
                _privTexPoolSlabCount--;
            }
            return nil;
        }
        [_privTexPoolSlabs addObject:fresh];
        if (privTexAllocBestFit(fresh, poolSize, align, &offset)) {
            chosen = fresh;
        }
    }
    if (!chosen) {
        return nil;
    }
    NVMTLTexture *tex = [chosen->heap newPooledTextureWithDescriptor:descriptor
                                                              offset:offset
                                                                size:rawSize
                                                               align:align
                                                                slab:chosen
                                                            poolSize:poolSize];
    if (!tex) {
        bool errIdle = false;
        {
            std::lock_guard<std::mutex> lock(_privTexPoolLock);
            privTexFreeRangeInsert(chosen->freeRanges, offset, poolSize);
            if (chosen->liveCount > 0u) {
                chosen->liveCount--;
            }
            if (chosen->liveCount == 0u && chosen->freeRanges.size() == 1u &&
                chosen->freeRanges[0].first == 0u && chosen->freeRanges[0].second == chosen->capacity) {
                chosen->idleSinceNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            }
            errIdle = [self trimEmptyPrivTexSlabsLocked:droppedSlabs];
        }
        [self releasePrivTexSlabsAsync:droppedSlabs];
        if (errIdle) {
            [self scheduleIdlePoolTrim];
        }
        return nil;
    }
    return static_cast<id<MTLTexture>>(tex);
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    if (id<MTLTexture> pooled = [self tryAllocPooledPrivateTextureWithDescriptor:descriptor]) {
        return pooled;
    }
    return static_cast<id<MTLTexture>>([[NVMTLTexture alloc] initWithDevice:self descriptor:descriptor]);
}

extern "C" Boolean IOSurfaceIsDisplayable(IOSurfaceRef surface) __attribute__((weak_import));

static constexpr uint64_t kIosurfCacheIdleNs = 200000000ull;      // 200 ms idle TTL (steady state)
static constexpr uint64_t kIosurfCacheSweepNs = 100000000ull;     // 100 ms sweep tick (steady state)
static constexpr uint64_t kIosurfCacheChurnIdleNs = 100000000ull; // 100 ms idle TTL during resize/animation churn
static constexpr uint64_t kIosurfCacheChurnSweepNs = 50000000ull; // 50 ms sweep tick during resize/animation churn
static constexpr uint64_t kIosurfCacheBacklogNs = 8000000ull;     // 8 ms pacing when backlog remains
static constexpr uint64_t kIosurfChurnWindowNs = 250000000ull;    // 250 ms sliding window for churn detection
static constexpr uint32_t kIosurfChurnThreshold = 8u;             // >= 8 distinct new IDs in window
static constexpr size_t kIosurfCacheMaxDropsPerSweep = 8u;
static constexpr uint64_t kIosurfCacheMaxAgeNs = 2000000000ull;   // 2 s max lifetime
static constexpr size_t kIosurfCacheMaxEntries = 64u;
static constexpr uint64_t kIosurfCacheMaxEntryBytes = 36ull * 1024ull * 1024ull;

- (bool)iosurfCacheInChurnAtNsLocked:(uint64_t)nowNs {
    const uint64_t oldest = _iosurfNewSidNs[(_iosurfNewSidIdx - kIosurfChurnThreshold) & 15u];
    return oldest != 0u && nowNs >= oldest && (nowNs - oldest) <= kIosurfChurnWindowNs;
}

- (void)releaseEvictedTexturesAsync:(std::vector<NVMTLTexture *> &)evicted {
    if (evicted.empty()) {
        return;
    }
    std::vector<NVMTLTexture *> heavy;
    for (NVMTLTexture *t : evicted) {
        if (t && !t.isPrivTexPooled) {
            heavy.push_back(t);
        }
    }
    // Pooled textures return to _privTexPool in O(1); only standalone IOAccelResource drops go off-thread.
    evicted.clear();
    if (!heavy.empty()) {
        [self releaseIosurfTexturesAsync:heavy];
    }
}

- (void)releasePrivTexSlabsAsync:(std::vector<NVMTLPrivTexPoolSlab *> &)dropped {
    if (dropped.empty()) {
        return;
    }
    dispatch_queue_t q = nil;
    {
        std::lock_guard<std::mutex> lock(_iosurfCacheLock);
        if (!_iosurfCacheClosed) {
            q = _iosurfTeardownQueue;
        }
    }
    if (!q) {
        dropped.clear();
        return;
    }
    NSMutableArray<NVMTLPrivTexPoolSlab *> *batch = [[NSMutableArray alloc] initWithCapacity:dropped.size()];
    for (NVMTLPrivTexPoolSlab *s : dropped) {
        if (s) {
            [batch addObject:s];
        }
    }
    dropped.clear();
    if (batch.count > 0u) {
        dispatch_async(q, ^{
            [batch removeAllObjects];
        });
    }
}

- (void)releaseIosurfTexturesAsync:(std::vector<NVMTLTexture *> &)gone {
    if (gone.empty()) {
        return;
    }
    dispatch_queue_t q = nil;
    {
        std::lock_guard<std::mutex> lock(_iosurfCacheLock);
        if (!_iosurfCacheClosed) {
            q = _iosurfTeardownQueue;
        }
    }
    if (!q) {
        gone.clear();
        return;
    }
    NSMutableArray<NVMTLTexture *> *batch = [[NSMutableArray alloc] initWithCapacity:gone.size()];
    for (NVMTLTexture *t : gone) {
        if (t) {
            [batch addObject:t];
        }
    }
    gone.clear();
    if (batch.count > 0u) {
        dispatch_async(q, ^{
            [batch removeAllObjects];
        });
    }
}

- (void)scheduleIosurfCacheSweep {
    bool go = false;
    uint64_t delayNs = kIosurfCacheSweepNs;
    {
        std::lock_guard<std::mutex> lock(_iosurfCacheLock);
        if (!_iosurfCacheClosed && !_iosurfCacheSweepScheduled && !_iosurfTexCache.empty()) {
            _iosurfCacheSweepScheduled = true;
            if (_iosurfCacheDropBacklog) {
                delayNs = kIosurfCacheBacklogNs;
            } else if ([self iosurfCacheInChurnAtNsLocked:clock_gettime_nsec_np(CLOCK_UPTIME_RAW)]) {
                delayNs = kIosurfCacheChurnSweepNs;
            }
            go = true;
        }
    }
    if (!go) {
        return;
    }
    __weak NVMTLDevice *weakSelf = self;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(delayNs)),
                   dispatch_get_global_queue(QOS_CLASS_UTILITY, 0),
                   ^{
                       NVMTLDevice *strongSelf = weakSelf;
                       if (strongSelf) {
                           [strongSelf sweepIosurfCache];
                       }
                   });
}

- (void)sweepIosurfCache {
    const uint64_t nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    std::vector<NVMTLTexture *> gone;
    bool reschedule = false;
    {
        std::lock_guard<std::mutex> lock(_iosurfCacheLock);
        uint64_t idleLimitNs =
            [self iosurfCacheInChurnAtNsLocked:nowNs] ? kIosurfCacheChurnIdleNs : kIosurfCacheIdleNs;
        const uint32_t pressure = [self vramPressureTier];
        if (pressure >= 2u) {
            idleLimitNs = 0ull;
        } else if (pressure >= 1u) {
            idleLimitNs >>= 1u;
        }
        bool hasMoreExpired = false;
        for (size_t i = 0u; i < _iosurfTexCache.size();) {
            auto &e = _iosurfTexCache[i];
            if (!e.tex) {
                if (_iosurfCacheBytes >= e.bytes) _iosurfCacheBytes -= e.bytes;
                _iosurfTexCache.erase(_iosurfTexCache.begin() + static_cast<ptrdiff_t>(i));
                continue;
            }
            const bool idle = (CFGetRetainCount((__bridge CFTypeRef)e.tex) == 1);
            if (idle) {
                if (e.parkedNs == 0u) {
                    e.parkedNs = nowNs;
                } else if ((nowNs >= e.parkedNs && (nowNs - e.parkedNs) >= idleLimitNs) ||
                           (nowNs >= e.bornNs && (nowNs - e.bornNs) >= kIosurfCacheMaxAgeNs)) {
                    if (gone.size() >= kIosurfCacheMaxDropsPerSweep) {
                        hasMoreExpired = true;
                        break;
                    }
                    gone.push_back(e.tex);
                    if (_iosurfCacheBytes >= e.bytes) _iosurfCacheBytes -= e.bytes;
                    _iosurfTexCache.erase(_iosurfTexCache.begin() + static_cast<ptrdiff_t>(i));
                    continue;
                }
            } else {
                e.parkedNs = 0u;
            }
            ++i;
        }
        _iosurfCacheDropBacklog = hasMoreExpired;
        _iosurfCacheSweepScheduled = false;
        reschedule = !_iosurfCacheClosed && !_iosurfTexCache.empty();
    }
    [self releaseIosurfTexturesAsync:gone];
    if (reschedule) {
        [self scheduleIosurfCacheSweep];
    }
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          iosurface:(IOSurfaceRef)iosurface
                                              plane:(NSUInteger)plane {
    if (!descriptor || !iosurface) {
        return nil;
    }
    const IOSurfaceID sid = IOSurfaceGetID(iosurface);
    const uint64_t pf = static_cast<uint64_t>(descriptor.pixelFormat);
    const bool isXr = (pf >= 552u && pf <= 555u);
    const bool cacheEligible = !_iosurfCacheDisabled && sid != 0u && !isXr &&
                               descriptor.arrayLength <= 1u && descriptor.sampleCount <= 1u &&
                               descriptor.depth <= 1u;
    size_t wantBpr = 0u;
    size_t wantAlloc = 0u;
    bool wantDisp = false;
    uint64_t nowNs = 0u;
    const MTLTextureSwizzleChannels wantSwiz = descriptor.swizzle;
    auto swizEq = [](MTLTextureSwizzleChannels a, MTLTextureSwizzleChannels b) {
        return a.red == b.red && a.green == b.green && a.blue == b.blue && a.alpha == b.alpha;
    };

    if (cacheEligible) {
        const size_t planes = IOSurfaceGetPlaneCount(iosurface);
        if (planes ? plane < planes : plane == 0u) {
            wantBpr = planes ? IOSurfaceGetBytesPerRowOfPlane(iosurface, plane) : IOSurfaceGetBytesPerRow(iosurface);
            wantAlloc = IOSurfaceGetAllocSize(iosurface);
            wantDisp = (!IOSurfaceIsDisplayable || IOSurfaceIsDisplayable(iosurface) != false);
            nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);

            NVMTLTexture *reused = nil;
            std::vector<NVMTLTexture *> gone;
            {
                std::lock_guard<std::mutex> lock(_iosurfCacheLock);
                const uint64_t idleLimitNs =
                    [self iosurfCacheInChurnAtNsLocked:nowNs] ? kIosurfCacheChurnIdleNs : kIosurfCacheIdleNs;
                for (size_t i = 0u; i < _iosurfTexCache.size();) {
                    auto &e = _iosurfTexCache[i];
                    if (!e.tex) {
                        if (_iosurfCacheBytes >= e.bytes) _iosurfCacheBytes -= e.bytes;
                        _iosurfTexCache.erase(_iosurfTexCache.begin() + static_cast<ptrdiff_t>(i));
                        continue;
                    }
                    const bool idle = (CFGetRetainCount((__bridge CFTypeRef)e.tex) == 1);
                    if (idle && e.parkedNs == 0u) {
                        e.parkedNs = nowNs;
                    }
                    if (idle && e.parkedNs != 0u &&
                        ((nowNs >= e.parkedNs && (nowNs - e.parkedNs) >= idleLimitNs) ||
                         (nowNs >= e.bornNs && (nowNs - e.bornNs) >= kIosurfCacheMaxAgeNs))) {
                        gone.push_back(e.tex);
                        if (_iosurfCacheBytes >= e.bytes) _iosurfCacheBytes -= e.bytes;
                        _iosurfTexCache.erase(_iosurfTexCache.begin() + static_cast<ptrdiff_t>(i));
                        continue;
                    }
                    if (idle && e.sid == sid && e.plane == plane &&
                        e.bytesPerRow == wantBpr && e.allocSize == wantAlloc && e.displayable == wantDisp &&
                        (nowNs >= e.bornNs ? (nowNs - e.bornNs) < kIosurfCacheMaxAgeNs : true) &&
                        e.tex.pixelFormat == descriptor.pixelFormat &&
                        e.tex.textureType == descriptor.textureType &&
                        e.tex.width == descriptor.width &&
                        e.tex.height == descriptor.height &&
                        e.tex.mipmapLevelCount == descriptor.mipmapLevelCount &&
                        e.tex.usage == descriptor.usage &&
                        e.storageMode == descriptor.storageMode &&
                        e.cpuCacheMode == descriptor.cpuCacheMode &&
                        e.hazardTrackingMode == descriptor.hazardTrackingMode &&
                        e.allowGpuOpt == (descriptor.allowGPUOptimizedContents ? true : false) &&
                        e.tex.subRectShadowTex == nil &&
                        e.tex.xrFloatShadowTex == nil &&
                        swizEq(e.tex.ticSwizzle, wantSwiz) &&
                        [e.tex isGpuIdle] &&
                        [e.tex setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateNonVolatile) {
                        // Lock _poolLock to prevent resolveTextureForTicHandle: from loading a concurrent weak ref
                        // between checking exclusive ownership and handing the wrapper to the caller.
                        std::lock_guard<std::mutex> poolLock(_poolLock);
                        if (CFGetRetainCount((__bridge CFTypeRef)e.tex) == 1) {
                            reused = e.tex;
                            e.parkedNs = 0u;
                            break;
                        }
                    }
                    ++i;
                }
            }
            [self releaseIosurfTexturesAsync:gone];
            if (reused) {
                reused.label = nil;
                return static_cast<id<MTLTexture>>(reused);
            }
        }
    }

    NVMTLTexture *created = [[NVMTLTexture alloc] initWithDevice:self
                                                      descriptor:descriptor
                                                       iosurface:iosurface
                                                           plane:plane];
    if (created && cacheEligible && wantBpr > 0u && created.subRectShadowTex == nil &&
        created.xrFloatShadowTex == nil && !created.isCompressedVram && created.hwLayout &&
        created.hwLayout->size_bytes <= kIosurfCacheMaxEntryBytes) {
        const uint64_t sz = created.hwLayout->size_bytes;
        std::vector<NVMTLTexture *> gone;
        bool needSweep = false;
        {
            std::lock_guard<std::mutex> lock(_iosurfCacheLock);
            bool seenRecently = false;
            for (IOSurfaceID r : _iosurfRecentSids) {
                if (r == sid) {
                    seenRecently = true;
                    break;
                }
            }
            if (!seenRecently) {
                _iosurfRecentSids[_iosurfRecentIdx & 63u] = sid;
                _iosurfRecentIdx = static_cast<uint8_t>((_iosurfRecentIdx + 1u) & 63u);
                _iosurfNewSidNs[_iosurfNewSidIdx & 15u] = nowNs;
                _iosurfNewSidIdx = static_cast<uint8_t>((_iosurfNewSidIdx + 1u) & 15u);
            }
            const bool inChurn = [self iosurfCacheInChurnAtNsLocked:nowNs];
            static constexpr uint64_t kIosurfCaps[4] = {
                96ull << 20, 128ull << 20, 160ull << 20, 192ull << 20,
            };
            const uint32_t pressure = [self vramPressureTier];
            const uint64_t maxTotalBytes =
                (pressure >= 3u) ? 0ull : ((pressure >= 2u) ? (32ull << 20) : kIosurfCaps[nvmtlVramTier(_hwInfo.vram_bytes)]);
            // During churn (e.g. interleaved window resize / Stage Manager), keep caching repeated
            // steady surfaces while skipping brand-new one-shot IOSurfaceIDs.
            if (!_iosurfCacheClosed && (!inChurn || seenRecently) && sz <= maxTotalBytes) {
                while (!_iosurfTexCache.empty() &&
                       (_iosurfTexCache.size() >= kIosurfCacheMaxEntries ||
                        _iosurfCacheBytes + sz > maxTotalBytes)) {
                    size_t victim = 0u;
                    bool victimIdle = false;
                    for (size_t i = 0u; i < _iosurfTexCache.size(); ++i) {
                        const auto &cand = _iosurfTexCache[i];
                        const bool cIdle = (!cand.tex || CFGetRetainCount((__bridge CFTypeRef)cand.tex) == 1);
                        if (i == 0u || (cIdle && !victimIdle) ||
                            (cIdle == victimIdle && cand.bornNs < _iosurfTexCache[victim].bornNs)) {
                            victim = i;
                            victimIdle = cIdle;
                        }
                    }
                    if (_iosurfTexCache[victim].tex) {
                        gone.push_back(_iosurfTexCache[victim].tex);
                    }
                    if (_iosurfCacheBytes >= _iosurfTexCache[victim].bytes) {
                        _iosurfCacheBytes -= _iosurfTexCache[victim].bytes;
                    }
                    _iosurfTexCache.erase(_iosurfTexCache.begin() + static_cast<ptrdiff_t>(victim));
                }
                if (sz <= maxTotalBytes) {
                    _iosurfTexCache.push_back({sid,
                                               plane,
                                               wantBpr,
                                               wantAlloc,
                                               wantDisp,
                                               descriptor.storageMode,
                                               descriptor.cpuCacheMode,
                                               descriptor.hazardTrackingMode,
                                               descriptor.allowGPUOptimizedContents ? true : false,
                                               sz,
                                               nowNs,
                                               0u,
                                               created});
                    _iosurfCacheBytes += sz;
                    needSweep = true;
                } else if (!_iosurfTexCache.empty()) {
                    needSweep = true;
                }
            } else if (!_iosurfCacheClosed && !_iosurfTexCache.empty()) {
                needSweep = true;
            }
        }
        [self releaseIosurfTexturesAsync:gone];
        if (needSweep) {
            [self scheduleIosurfCacheSweep];
        }
    }
    return static_cast<id<MTLTexture>>(created);
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                             buffer:(id<MTLBuffer>)buffer
                                             offset:(NSUInteger)offset
                                        bytesPerRow:(NSUInteger)bytesPerRow {
    if (!buffer || !descriptor) {
        return nil;
    }
    return [buffer newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow];
}

- (nullable id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:
                                             (MTLIndirectCommandBufferDescriptor *)descriptor
                                                                maxCommandCount:(NSUInteger)maxCount
                                                                        options:(MTLResourceOptions)options {
    return static_cast<id<MTLIndirectCommandBuffer>>([[NVMTLIndirectCommandBuffer alloc] initWithDevice:self
                                                                                             descriptor:descriptor
                                                                                        maxCommandCount:maxCount
                                                                                                options:options]);
}

- (nullable id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:
                                             (MTLIndirectCommandBufferDescriptor *)descriptor
                                                                       maxCount:(NSUInteger)maxCount
                                                                        options:(MTLResourceOptions)options {
    return [self newIndirectCommandBufferWithDescriptor:descriptor maxCommandCount:maxCount options:options];
}

- (nullable id)newIndirectComputeCommandEncoderWithBuffer:(id<MTLBuffer>)buffer {
    if (!buffer || ![buffer isKindOfClass:[NVMTLBuffer class]]) {
        return nil;
    }
    return [[NVMTLIndirectComputeCommand alloc] initWithBuffer:static_cast<NVMTLBuffer *>(buffer) commandIndex:0u];
}

- (nullable id)newIndirectRenderCommandEncoderWithBuffer:(id<MTLBuffer>)buffer {
    if (!buffer || ![buffer isKindOfClass:[NVMTLBuffer class]]) {
        return nil;
    }
    return [[NVMTLIndirectRenderCommand alloc] initWithBuffer:static_cast<NVMTLBuffer *>(buffer) commandIndex:0u];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return static_cast<id<MTLVisibleFunctionTable>>([[NVMTLVisibleFunctionTable alloc] initWithDevice:self
                                                                                           descriptor:descriptor]);
}

static NSData *extractLibraryContainerData(id<MTLLibrary> library) {
    if (!library) {
        return nil;
    }
    if ([library isKindOfClass:[NVMTLLibrary class]]) {
        return static_cast<NVMTLLibrary *>(library).metallibData;
    }
    SEL ldcSel = sel_registerName("libraryDataContents");
    if ([library respondsToSelector:ldcSel]) {
        id obj = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(library, ldcSel);
        if ([obj isKindOfClass:[NSData class]]) {
            return static_cast<NSData *>(obj);
        }
        if (obj) {
            dispatch_data_t dd = static_cast<dispatch_data_t>(obj);
            size_t total = dispatch_data_get_size(dd);
            if (total > 0u) {
                NSMutableData *buf = [NSMutableData dataWithCapacity:total];
                dispatch_data_apply(dd, ^bool(dispatch_data_t, size_t, const void *ptr, size_t sz) {
                    [buf appendBytes:ptr length:sz];
                    return true;
                });
                return buf;
            }
        }
    }
    return nil;
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError *_Nullable *_Nullable)error {
    if (!library) {
        if (error) {
            *error = [NSError errorWithDomain:MTLDynamicLibraryDomain
                                         code:MTLDynamicLibraryErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Library must not be nil"}];
        }
        return nil;
    }
    NSData *mtlbData = extractLibraryContainerData(library);
    if (!mtlbData || mtlbData.length < 4u) {
        if (error) {
            *error = [NSError errorWithDomain:MTLDynamicLibraryDomain
                                         code:MTLDynamicLibraryErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Library has no metallib payload"}];
        }
        return nil;
    }
    return static_cast<id<MTLDynamicLibrary>>([[NVMTLDynamicLibrary alloc] initWithDevice:self
                                                                                  library:library
                                                                             metallibData:mtlbData
                                                                                    error:error]);
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library
                                  computeDescriptor:(nullable MTLComputePipelineDescriptor *)descriptor
                                              error:(NSError *_Nullable *_Nullable)error {
    (void)descriptor;
    return [self newDynamicLibrary:library error:error];
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url
                                                   options:(NSUInteger)options
                                                     error:(NSError *_Nullable *_Nullable)error {
    if (!url) {
        if (error) {
            *error = [NSError errorWithDomain:MTLDynamicLibraryDomain
                                         code:MTLDynamicLibraryErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"URL must not be nil"}];
        }
        return nil;
    }
    NSData *data = [NSData dataWithContentsOfURL:url options:0 error:error];
    if (!data || data.length < 4u) {
        return nil;
    }
    if (memcmp(data.bytes, "MTLB", 4u) == 0) {
        dispatch_data_t dd = dispatch_data_create(
            data.bytes, data.length, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> lib = [self newLibraryWithData:dd error:error];
        if (!lib) {
            return nil;
        }
        return static_cast<id<MTLDynamicLibrary>>([[NVMTLDynamicLibrary alloc] initWithDevice:self
                                                                                      library:lib
                                                                                 metallibData:data
                                                                                        error:error]);
    }
    return static_cast<id<MTLDynamicLibrary>>([[NVMTLDynamicLibrary alloc] initWithURL:url
                                                                                device:static_cast<id<MTLDevice>>(self)
                                                                               options:options
                                                                                 error:error]);
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    return [self newDynamicLibraryWithURL:url options:0u error:error];
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibraryFromURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    return [self newDynamicLibraryWithURL:url options:0u error:error];
}

- (nullable id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor {
    return static_cast<id<MTLSamplerState>>([[NVMTLSamplerState alloc] initWithDevice:self descriptor:descriptor]);
}

- (nullable id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor {
    return static_cast<id<MTLDepthStencilState>>([[NVMTLDepthStencilState alloc] initWithDevice:self
                                                                                     descriptor:descriptor]);
}

- (nullable id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor {
    return static_cast<id<MTLHeap>>([[NVMTLHeap alloc] initWithDevice:self descriptor:descriptor]);
}

- (nullable id<MTLResidencySet>)newResidencySetWithDescriptor:(MTLResidencySetDescriptor *)desc
                                                        error:(NSError *_Nullable *_Nullable)error
    API_AVAILABLE(macos(15.0)) {
    if (!desc) {
        if (error) {
            *error =
                [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                    code:MTLCommandBufferErrorInternal
                                userInfo:@{NSLocalizedDescriptionKey : @"Residency set descriptor must not be nil"}];
        }
        return nil;
    }
    return static_cast<id<MTLResidencySet>>([[NVMTLResidencySet alloc] initWithDevice:self descriptor:desc]);
}

- (void)registerActiveResidencySet:(NVMTLResidencySet *)residencySet {
    if (!residencySet) {
        return;
    }
    std::lock_guard<std::mutex> lock(_activeResidencyLock);
    if (!_activeResidencySets) {
        _activeResidencySets = [NSHashTable weakObjectsHashTable];
    }
    [_activeResidencySets addObject:residencySet];
    _activeResidencySetCount.store(static_cast<uint32_t>(_activeResidencySets.count), std::memory_order_release);
}

- (void)unregisterActiveResidencySet:(NVMTLResidencySet *)residencySet {
    if (!residencySet) {
        return;
    }
    std::lock_guard<std::mutex> lock(_activeResidencyLock);
    if (_activeResidencySets) {
        [_activeResidencySets removeObject:residencySet];
        _activeResidencySetCount.store(static_cast<uint32_t>(_activeResidencySets.count), std::memory_order_release);
    }
}

- (BOOL)hasActiveResidencySets {
    return _activeResidencySetCount.load(std::memory_order_acquire) != 0u;
}

- (NSArray<NVMTLResidencySet *> *)activeResidencySetsSnapshot NS_RETURNS_RETAINED {
    if (_activeResidencySetCount.load(std::memory_order_acquire) == 0u) {
        return @[];
    }
    std::lock_guard<std::mutex> lock(_activeResidencyLock);
    if (!_activeResidencySets || _activeResidencySets.count == 0u) {
        _activeResidencySetCount.store(0u, std::memory_order_release);
        return @[];
    }
    NSArray<NVMTLResidencySet *> *snap = _activeResidencySets.allObjects;
    _activeResidencySetCount.store(static_cast<uint32_t>(snap.count), std::memory_order_release);
    return snap ? snap : @[];
}

struct NVMTLDeferredObjRelease {
    static constexpr size_t kInlineCap = 8u;
    id inlineBuf[kInlineCap] = {nil};
    size_t count = 0u;
    std::vector<id> overflow;

    void push(id obj) {
        if (!obj) {
            return;
        }
        if (count < kInlineCap) {
            inlineBuf[count++] = obj;
        } else {
            overflow.push_back(obj);
        }
    }
};

- (void *_Nullable)registerGpuVa:(uint64_t)gpuVa
                          length:(uint64_t)length
                        resource:(id)resource
                        priority:(uint8_t)priority
                          isHeap:(BOOL)isHeap {
    if (gpuVa == 0u || length == 0u || !resource) {
        return nullptr;
    }
    const uint64_t endVa = (UINT64_MAX - gpuVa >= length) ? (gpuVa + length) : UINT64_MAX;
    auto *node = new NVMTLGpuVaNode();
    node->baseVa = gpuVa;
    node->endVa = endVa;
    node->length = length;
    node->rawPtr = (__bridge void *)resource;
    node->weakRes = resource;
    node->priority = priority;
    {
        std::lock_guard<std::mutex> lock(_gpuVaMapLock);
        auto &table = isHeap ? _gpuVaHeapMap : _gpuVaBufMap;
        NVMTLGpuVaNode *&head = table[gpuVa];
        node->prev = nullptr;
        node->next = head;
        if (head) {
            head->prev = node;
        }
        head = node;
    }
    return node;
}

- (void)unregisterGpuVaNode:(void *_Nullable)nodePtr isHeap:(BOOL)isHeap {
    auto *node = static_cast<NVMTLGpuVaNode *>(nodePtr);
    if (!node) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(_gpuVaMapLock);
        auto &table = isHeap ? _gpuVaHeapMap : _gpuVaBufMap;
        if (node->prev) {
            node->prev->next = node->next;
        } else {
            auto it = table.find(node->baseVa);
            if (it != table.end() && it->second == node) {
                if (node->next) {
                    it->second = node->next;
                } else {
                    table.erase(it);
                }
            }
        }
        if (node->next) {
            node->next->prev = node->prev;
        }
        node->prev = nullptr;
        node->next = nullptr;
    }
    delete node;
}

static id _Nullable lookupInGpuVaMap(std::map<uint64_t, NVMTLGpuVaNode *> &table,
                                     uint64_t gpuVa,
                                     int maxBackSteps,
                                     uint64_t *outOffset,
                                     uint64_t *outRemaining,
                                     NVMTLDeferredObjRelease &deferredRelease) {
    if (table.empty()) {
        return nil;
    }
    auto it = table.upper_bound(gpuVa);
    int steps = 0;
    while (it != table.begin() && steps < maxBackSteps) {
        --it;
        ++steps;
        const uint64_t baseVa = it->first;
        id best = nil;
        uint8_t bestPrio = 0u;
        uint64_t bestEnd = 0u;
        for (NVMTLGpuVaNode *cur = it->second; cur != nullptr; cur = cur->next) {
            if (gpuVa >= baseVa && gpuVa < cur->endVa) {
                id strong = cur->weakRes;
                if (strong) {
                    deferredRelease.push(strong);
                    if (!best || cur->priority > bestPrio ||
                        (cur->priority == bestPrio && cur->endVa < bestEnd)) {
                        best = strong;
                        bestPrio = cur->priority;
                        bestEnd = cur->endVa;
                    }
                }
            }
        }
        if (best) {
            if (outOffset) {
                *outOffset = gpuVa - baseVa;
            }
            if (outRemaining) {
                *outRemaining = bestEnd - gpuVa;
            }
            return best;
        }
    }
    return nil;
}

- (nullable id)resolveResourceForGpuVa:(uint64_t)gpuVa
                             outOffset:(nullable uint64_t *)outOffset
                    outRemainingLength:(nullable uint64_t *)outRemaining {
    if (outOffset) {
        *outOffset = 0u;
    }
    if (outRemaining) {
        *outRemaining = 0u;
    }
    if (gpuVa == 0u) {
        return nil;
    }
    NVMTLDeferredObjRelease deferredRelease;
    id found = nil;
    {
        std::lock_guard<std::mutex> lock(_gpuVaMapLock);
        // Check live buffers first (up to 8 overlapping sub-buffers/entries backwards).
        found = lookupInGpuVaMap(_gpuVaBufMap, gpuVa, 8, outOffset, outRemaining, deferredRelease);
        if (!found) {
            // Fallback to live heaps (handles raw GPUVAs inside placement/aliased heaps).
            found = lookupInGpuVaMap(_gpuVaHeapMap, gpuVa, 64, outOffset, outRemaining, deferredRelease);
        }
    }
    return found;
}

- (nullable id<MTLFence>)newFence {
    return static_cast<id<MTLFence>>([[NVMTLFence alloc] initWithDevice:self]);
}

- (NSArray<id<MTLCounterSet>> *)ensureCounterSetsLocked {
    if (!_counterSets) {
        NVMTLCounter *tsCounter = [[NVMTLCounter alloc] initWithName:MTLCommonCounterTimestamp];
        NVMTLCounterSet *tsSet = [[NVMTLCounterSet alloc] initWithName:MTLCommonCounterSetTimestamp
                                                              counters:@[ static_cast<id<MTLCounter>>(tsCounter) ]];

        NSArray<id<MTLCounter>> *statCounters = @[
            static_cast<id<MTLCounter>>([[NVMTLCounter alloc] initWithName:MTLCommonCounterTessellationInputPatches]),
            static_cast<id<MTLCounter>>([[NVMTLCounter alloc] initWithName:MTLCommonCounterVertexInvocations]),
            static_cast<id<MTLCounter>>(
                [[NVMTLCounter alloc] initWithName:MTLCommonCounterPostTessellationVertexInvocations]),
            static_cast<id<MTLCounter>>([[NVMTLCounter alloc] initWithName:MTLCommonCounterClipperInvocations]),
            static_cast<id<MTLCounter>>([[NVMTLCounter alloc] initWithName:MTLCommonCounterClipperPrimitivesOut]),
            static_cast<id<MTLCounter>>([[NVMTLCounter alloc] initWithName:MTLCommonCounterFragmentInvocations]),
        ];
        NVMTLCounterSet *statSet = [[NVMTLCounterSet alloc] initWithName:MTLCommonCounterSetStatistic
                                                                counters:statCounters];
        // Keep MTLCommonCounterSetTimestamp at index 0 for internal timestamp calibration fallback.
        _counterSets = @[ static_cast<id<MTLCounterSet>>(tsSet), static_cast<id<MTLCounterSet>>(statSet) ];
    }
    return _counterSets;
}

- (nullable NSArray<id<MTLCounterSet>> *)counterSets {
    std::lock_guard<std::mutex> lock(_tsCalibLock);
    return [self ensureCounterSetsLocked];
}

- (BOOL)statisticsCountersEnabled {
    return _statisticsCountersEnabled.load(std::memory_order_acquire) ? YES : NO;
}

- (void)markStatisticsCountersEnabled {
    _statisticsCountersEnabled.store(true, std::memory_order_release);
}

- (BOOL)hasCounterSampleBuffers {
    return _hasCounterSampleBuffers.load(std::memory_order_acquire) ? YES : NO;
}

- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)samplingPoint {
    switch (samplingPoint) {
    case MTLCounterSamplingPointAtStageBoundary:
    case MTLCounterSamplingPointAtDrawBoundary:
    case MTLCounterSamplingPointAtDispatchBoundary:
    case MTLCounterSamplingPointAtBlitBoundary:
        return YES;
    default:
        return NO;
    }
}

- (nullable id<MTLCounterSampleBuffer>)newCounterSampleBufferWithDescriptor:
                                           (MTLCounterSampleBufferDescriptor *)descriptor
                                                                      error:(NSError *_Nullable *_Nullable)error {
    NVMTLCounterSampleBuffer *csb = [[NVMTLCounterSampleBuffer alloc] initWithDevice:self
                                                                          descriptor:descriptor
                                                                               error:error];
    if (csb) {
        _hasCounterSampleBuffers.store(true, std::memory_order_release);
    }
    return static_cast<id<MTLCounterSampleBuffer>>(csb);
}

- (nullable NSData *)resolveCounters:(id<MTLCounterSampleBuffer>)sampleBuffer withRange:(NSRange)range {
    if (!sampleBuffer) {
        return nil;
    }
    return [sampleBuffer resolveCounterRange:range];
}

- (uint64_t)queryTimestampFrequency {
    // Hardware PTIMER runs at 1 GHz (1 ns ticks) across Turing through Blackwell.
    return 1000000000ull;
}

- (void)sampleTimestamps:(MTLTimestamp *)cpuTimestamp gpuTimestamp:(MTLTimestamp *)gpuTimestamp {
    uint64_t cpuBase = 0u;
    uint64_t gpuBase = 0u;
    BOOL calibrated = NO;

    const uint64_t queryNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    constexpr uint64_t maxAgeNs = 1000000000ULL;
    if (_statusPage != nullptr) {
        for (uint32_t attempt = 0u; attempt < 8u; ++attempt) {
            const uint32_t seq0 = __atomic_load_n(&_statusPage->ptimerSeq, __ATOMIC_ACQUIRE);
            if ((seq0 & 1u) != 0u) {
                continue;
            }
            const uint64_t h = __atomic_load_n(&_statusPage->ptimerCalibHostNs, __ATOMIC_RELAXED);
            const uint64_t g = __atomic_load_n(&_statusPage->ptimerCalibGpuNs, __ATOMIC_RELAXED);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t seq1 = __atomic_load_n(&_statusPage->ptimerSeq, __ATOMIC_ACQUIRE);
            if (seq0 == seq1 && h != 0u && g != 0u && queryNs - h < maxAgeNs) {
                cpuBase = h;
                gpuBase = g;
                calibrated = YES;
                break;
            }
        }
    }

    if (!calibrated) {
        std::lock_guard<std::mutex> lock(_tsCalibLock);
        if (!_tsCalibrated || clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - _tsCpuBaseNs >= maxAgeNs) {
            _tsCalibrated = NO;
            MTLCounterSampleBufferDescriptor *desc = [[MTLCounterSampleBufferDescriptor alloc] init];
            NSArray<id<MTLCounterSet>> *sets = [self ensureCounterSetsLocked];
            desc.counterSet = sets.firstObject;
            constexpr NSUInteger sampleCount = 3u;
            desc.sampleCount = sampleCount;
            desc.storageMode = MTLStorageModeShared;
            NVMTLCounterSampleBuffer *csb = [[NVMTLCounterSampleBuffer alloc] initWithDevice:self
                                                                                  descriptor:desc
                                                                                       error:nil];
            if (csb) {
                std::lock_guard<std::mutex> uploadLock(_shaderUploadLock);
                if (!_shaderUploadQueue) {
                    _shaderUploadQueue = [[NVMTLCommandQueue alloc] initAsyncCopyQueueWithDevice:self
                                                                           maxCommandBufferCount:16u];
                }
                uint64_t bestSpan = UINT64_MAX;
                for (NSUInteger i = 0; i < sampleCount; ++i) {
                    id<MTLCommandBuffer> cb = [_shaderUploadQueue commandBuffer];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    if (!blit) {
                        break;
                    }
                    [blit sampleCountersInBuffer:static_cast<id<MTLCounterSampleBuffer>>(csb)
                                   atSampleIndex:i
                                     withBarrier:YES];
                    [blit endEncoding];
                    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    [cb commit];
                    [cb waitUntilCompleted];
                    const uint64_t span = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0;
                    if (cb.status != MTLCommandBufferStatusCompleted || cb.error) {
                        break;
                    }
                    NSData *resolved = [csb resolveCounterRange:NSMakeRange(i, 1u)];
                    if (resolved.length < sizeof(uint64_t) || span >= bestSpan) {
                        continue;
                    }
                    uint64_t sample = MTLCounterErrorValue;
                    memcpy(&sample, resolved.bytes, sizeof(sample));
                    if (sample != 0 && sample != MTLCounterErrorValue) {
                        bestSpan = span;
                        _tsCpuBaseNs = t0 + span / 2u;
                        _tsGpuBaseNs = sample;
                        _tsCalibrated = YES;
                    }
                }
            }
        }
        calibrated = _tsCalibrated;
        cpuBase = _tsCpuBaseNs;
        gpuBase = _tsGpuBaseNs;
    }

    uint64_t nowCpu = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (cpuTimestamp) {
        *cpuTimestamp = nowCpu;
    }
    if (gpuTimestamp) {
        if (calibrated) {
            int64_t delta = static_cast<int64_t>(nowCpu) - static_cast<int64_t>(cpuBase);
            *gpuTimestamp = static_cast<uint64_t>(static_cast<int64_t>(gpuBase) + delta);
        } else {
            *gpuTimestamp = nowCpu;
        }
    }
}

- (nullable id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                                        options:(NSUInteger)options
                                                          error:(NSError *_Nullable *_Nullable)error {
    return static_cast<id<MTLBinaryArchive>>([[NVMTLBinaryArchive alloc] initWithDevice:self
                                                                             descriptor:descriptor
                                                                                options:options
                                                                                  error:error]);
}

- (nullable id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                                          error:(NSError *_Nullable *_Nullable)error {
    return [self newBinaryArchiveWithDescriptor:descriptor options:0u error:error];
}

- (nullable id)newPipelineLibraryWithFilePath:(NSString *)filepath error:(NSError *_Nullable *_Nullable)error {
    return [[NVMTLPipelineLibrary alloc] initWithDevice:self filePath:filepath error:error];
}

static inline uint64_t nvmtlMix64(uint64_t h, uint64_t v) {
    return h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

static bool nvmtlHasLinkedFunctions(MTLLinkedFunctions *lf) {
    if (!lf) {
        return false;
    }
    return lf.functions.count > 0u || lf.privateFunctions.count > 0u || lf.binaryFunctions.count > 0u ||
           lf.groups.count > 0u;
}

static bool nvmtlRenderPsoCacheKey(MTLRenderPipelineDescriptor *descriptor,
                                   uint64_t *outHash,
                                   const void **outVsPtr,
                                   const void **outFsPtr,
                                   uint32_t *outSpiFlags) {
    if (!descriptor || descriptor.binaryArchives.count > 0u || descriptor.supportIndirectCommandBuffers) {
        return false;
    }
    if ([descriptor respondsToSelector:@selector(vertexLinkedFunctions)] &&
        nvmtlHasLinkedFunctions(descriptor.vertexLinkedFunctions)) {
        return false;
    }
    if (@available(macOS 14.0, *)) {
        if (nvmtlHasLinkedFunctions(descriptor.fragmentLinkedFunctions)) {
            return false;
        }
    }
    if ([descriptor respondsToSelector:@selector(vertexPreloadedLibraries)] &&
        descriptor.vertexPreloadedLibraries.count > 0u) {
        return false;
    }
    if ([descriptor respondsToSelector:@selector(fragmentPreloadedLibraries)] &&
        descriptor.fragmentPreloadedLibraries.count > 0u) {
        return false;
    }
    id<MTLFunction> vs = descriptor.vertexFunction;
    id<MTLFunction> fs = descriptor.fragmentFunction;
    if (!vs && !fs) {
        return false;
    }
    uint32_t flags = 0u;
    if (descriptor.rasterizationEnabled) {
        flags |= (1u << 0);
    }
    if (descriptor.alphaToCoverageEnabled) {
        flags |= (1u << 1);
    }
    if (descriptor.alphaToOneEnabled) {
        flags |= (1u << 2);
    }
    static const SEL glModeSel = sel_registerName("openGLModeEnabled");
    if ([descriptor respondsToSelector:glModeSel] &&
        reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, glModeSel)) {
        flags |= (1u << 3);
    }
    static const SEL logicEnSel = sel_registerName("isLogicOperationEnabled");
    if ([descriptor respondsToSelector:logicEnSel] &&
        reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, logicEnSel)) {
        flags |= (1u << 4);
        static const SEL logicOpSel = sel_registerName("logicOperation");
        if ([descriptor respondsToSelector:logicOpSel]) {
            const uint32_t op = static_cast<uint32_t>(
                reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, logicOpSel) & 0xfu);
            flags |= (op << 8);
        }
    }
    static const SEL psizeVsSel = sel_registerName("isPointSizeOutputVS");
    if ([descriptor respondsToSelector:psizeVsSel] &&
        reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, psizeVsSel)) {
        flags |= (1u << 5);
    }
    static const SEL pcoordLlSel = sel_registerName("isPointCoordLowerLeft");
    if ([descriptor respondsToSelector:pcoordLlSel] &&
        reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, pcoordLlSel)) {
        flags |= (1u << 6);
    }
    static const SEL dsWriteDisSel = sel_registerName("isDepthStencilWriteDisabled");
    if ([descriptor respondsToSelector:dsWriteDisSel] &&
        reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, dsWriteDisSel)) {
        flags |= (1u << 7);
    }
    const void *vsPtr = (__bridge const void *)vs;
    const void *fsPtr = (__bridge const void *)fs;
    uint64_t h = 0xcbf29ce484222325ull;
    h = nvmtlMix64(h, reinterpret_cast<uintptr_t>(vsPtr));
    h = nvmtlMix64(h, reinterpret_cast<uintptr_t>(fsPtr));
    h = nvmtlMix64(h, flags);
    h = nvmtlMix64(h, static_cast<uint64_t>(descriptor.rasterSampleCount));
    h = nvmtlMix64(h, static_cast<uint64_t>(descriptor.depthAttachmentPixelFormat));
    h = nvmtlMix64(h, static_cast<uint64_t>(descriptor.stencilAttachmentPixelFormat));
    h = nvmtlMix64(h, static_cast<uint64_t>(descriptor.colorAttachments[0].pixelFormat));
    NSString *lbl = descriptor.label;
    h = nvmtlMix64(h, lbl ? static_cast<uint64_t>(lbl.hash) : 0ull);
    *outHash = h;
    *outVsPtr = vsPtr;
    *outFsPtr = fsPtr;
    *outSpiFlags = flags;
    return true;
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                                      error:(NSError *_Nullable *_Nullable)error {
    uint64_t keyHash = 0ull;
    const void *vsPtr = nullptr;
    const void *fsPtr = nullptr;
    uint32_t spiFlags = 0u;
    const bool cacheable = nvmtlRenderPsoCacheKey(descriptor, &keyHash, &vsPtr, &fsPtr, &spiFlags);
    if (cacheable) {
        std::lock_guard<std::mutex> lock(_renderPsoCacheLock);
        NVMTLRenderPipelineState *hit = _renderPsoCache.find(keyHash, vsPtr, fsPtr, spiFlags, descriptor);
        if (hit) {
            return static_cast<id<MTLRenderPipelineState>>(hit);
        }
    }
    MTLRenderPipelineDescriptor *descCopy = cacheable ? [descriptor copy] : nil;
    MTLRenderPipelineDescriptor *buildDesc = descCopy ? descCopy : descriptor;
    NVMTLRenderPipelineState *pso = [[NVMTLRenderPipelineState alloc] initWithDevice:self
                                                                          descriptor:buildDesc
                                                                             options:MTLPipelineOptionNone
                                                                               error:error];
    if (pso && descCopy) {
        MTLRenderPipelineDescriptor *evictedDesc = nil;
        NVMTLRenderPipelineState *evictedPso = nil;
        {
            std::lock_guard<std::mutex> lock(_renderPsoCacheLock);
            NVMTLRenderPipelineState *existing = _renderPsoCache.find(keyHash, vsPtr, fsPtr, spiFlags, descCopy);
            if (existing) {
                return static_cast<id<MTLRenderPipelineState>>(existing);
            }
            _renderPsoCache.insert(keyHash, vsPtr, fsPtr, spiFlags, descCopy, pso, &evictedDesc, &evictedPso);
        }
        (void)evictedDesc;
        (void)evictedPso;
    }
    return static_cast<id<MTLRenderPipelineState>>(pso);
}

struct NVMTLGLVMBridge {
    using ContextCreateFn = void *(*)(void);
    using ContextDisposeFn = void (*)(void *);
    using DisposeModuleFn = void (*)(void *);
    using WriteBitcodeFn = void *(*)(void *);
    using GetBufStartFn = const char *(*)(void *);
    using GetBufSizeFn = size_t (*)(void *);
    using DisposeBufFn = void (*)(void *);
    using GenerateIRFn = void *(*)(void *, const void *, size_t);

    ContextCreateFn contextCreate = nullptr;
    ContextDisposeFn contextDispose = nullptr;
    DisposeModuleFn disposeModule = nullptr;
    WriteBitcodeFn writeBitcode = nullptr;
    GetBufStartFn getBufStart = nullptr;
    GetBufSizeFn getBufSize = nullptr;
    DisposeBufFn disposeBuf = nullptr;
    GenerateIRFn generateIR = nullptr;
    bool ready = false;
};

static const NVMTLGLVMBridge &getGLVMBridge(void) {
    static NVMTLGLVMBridge sBridge {};
    static dispatch_once_t sOnce;
    dispatch_once(&sOnce, ^{
        struct Pair {
            const char *glvmPath;
            const char *llvmPath;
        };
        static const Pair kPairs[] {
            {
                "/System/Library/Frameworks/OpenGL.framework/Versions/A/Libraries/libGLVMPlugin32023.dylib",
                "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/32023/Libraries/libLLVM.dylib",
            },
            {
                "/System/Library/Frameworks/OpenGL.framework/Versions/A/Libraries/libGLVMPlugin.dylib",
                "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/A/Libraries/libLLVMContainer.dylib",
            },
        };
        for (const Pair &p : kPairs) {
            void *hGlvm = dlopen(p.glvmPath, RTLD_LAZY | RTLD_LOCAL);
            void *hLlvm = hGlvm ? dlopen(p.llvmPath, RTLD_LAZY | RTLD_LOCAL) : nullptr;
            if (!hGlvm || !hLlvm) {
                if (hLlvm) {
                    dlclose(hLlvm);
                }
                if (hGlvm) {
                    dlclose(hGlvm);
                }
                continue;
            }
            NVMTLGLVMBridge b {};
            b.contextCreate = reinterpret_cast<NVMTLGLVMBridge::ContextCreateFn>(dlsym(hLlvm, "LLVMContextCreate"));
            b.contextDispose = reinterpret_cast<NVMTLGLVMBridge::ContextDisposeFn>(dlsym(hLlvm, "LLVMContextDispose"));
            b.disposeModule = reinterpret_cast<NVMTLGLVMBridge::DisposeModuleFn>(dlsym(hLlvm, "LLVMDisposeModule"));
            b.writeBitcode =
                reinterpret_cast<NVMTLGLVMBridge::WriteBitcodeFn>(dlsym(hLlvm, "LLVMWriteBitcodeToMemoryBuffer"));
            b.getBufStart = reinterpret_cast<NVMTLGLVMBridge::GetBufStartFn>(dlsym(hLlvm, "LLVMGetBufferStart"));
            b.getBufSize = reinterpret_cast<NVMTLGLVMBridge::GetBufSizeFn>(dlsym(hLlvm, "LLVMGetBufferSize"));
            b.disposeBuf = reinterpret_cast<NVMTLGLVMBridge::DisposeBufFn>(dlsym(hLlvm, "LLVMDisposeMemoryBuffer"));
            b.generateIR = reinterpret_cast<NVMTLGLVMBridge::GenerateIRFn>(dlsym(hGlvm, "oglCodeGenServiceGenerateIR"));
            if (b.contextCreate &&
                b.contextDispose &&
                b.disposeModule &&
                b.writeBitcode &&
                b.getBufStart &&
                b.getBufSize &&
                b.disposeBuf &&
                b.generateIR) {
                b.ready = true;
                sBridge = b;
                break;
            }
            dlclose(hLlvm);
            dlclose(hGlvm);
        }
    });
    return sBridge;
}

static NSData *_Nullable copyInputsDescriptionData(id _Nullable inputsDescription) {
    if (!inputsDescription) {
        return nil;
    }
    if ([inputsDescription isKindOfClass:[NSData class]]) {
        return [static_cast<NSData *>(inputsDescription) copy];
    }
    dispatch_data_t dd = static_cast<dispatch_data_t>(inputsDescription);
    const size_t total = dispatch_data_get_size(dd);
    if (total == 0u) {
        return nil;
    }
    NSMutableData *buf = [NSMutableData dataWithCapacity:total];
    dispatch_data_apply(dd, ^bool(dispatch_data_t, size_t, const void *ptr, size_t sz) {
        [buf appendBytes:ptr length:sz];
        return true;
    });
    return buf;
}

static NSData *_Nullable translateGLIRToAirBitcode(const void *glir) {
    if (!glir) {
        return nil;
    }
    uint32_t payloadSize = 0u;
    memcpy(&payloadSize, glir, sizeof(payloadSize));
    // oglCodeGenServiceGenerateIR reads a 4-byte header unconditionally before checking size.
    if (payloadSize < 4u || payloadSize > (64u << 20)) {
        return nil;
    }
    const NVMTLGLVMBridge &bridge = getGLVMBridge();
    if (!bridge.ready) {
        return nil;
    }

    static std::mutex sGlvmLock;
    std::lock_guard<std::mutex> lock(sGlvmLock);

    void *ctx = bridge.contextCreate();
    if (!ctx) {
        return nil;
    }
    const uint8_t *payload = static_cast<const uint8_t *>(glir) + sizeof(uint32_t);
    void *mod = bridge.generateIR(ctx, payload, static_cast<size_t>(payloadSize));
    if (!mod) {
        bridge.contextDispose(ctx);
        return nil;
    }
    void *mb = bridge.writeBitcode(mod);
    NSData *airData = nil;
    if (mb) {
        const char *ptr = bridge.getBufStart(mb);
        const size_t sz = bridge.getBufSize(mb);
        if (ptr && sz >= 4u) {
            airData = [NSData dataWithBytes:ptr length:sz];
        }
        bridge.disposeBuf(mb);
    }
    bridge.disposeModule(mod);
    bridge.contextDispose(ctx);
    return airData;
}

static NVAirStage airStageFromMtlFunctionType(MTLFunctionType fnType) {
    switch (fnType) {
    case MTLFunctionTypeVertex:
        return NVAIR_STAGE_VERTEX;
    case MTLFunctionTypeFragment:
        return NVAIR_STAGE_FRAGMENT;
    case MTLFunctionTypeKernel:
    default:
        return NVAIR_STAGE_COMPUTE;
    }
}

- (nullable id<MTLFunction>)newFunctionWithGLCoreIR:(void *)ir
                                  inputsDescription:(nullable id)inputsDescription
                                       functionType:(MTLFunctionType)functionType {
    NSData *airData = translateGLIRToAirBitcode(ir);
    if (!airData || airData.length < 4u) {
        return nil;
    }
    NSData *inputsData = copyInputsDescriptionData(inputsDescription);
    const NVAirStage stage = airStageFromMtlFunctionType(functionType);
    NSString *name = (stage == NVAIR_STAGE_VERTEX)
                         ? @"vertexShader"
                         : ((stage == NVAIR_STAGE_FRAGMENT) ? @"fragmentShader" : @"computeShader");
    return static_cast<id<MTLFunction>>([[NVMTLFunction alloc] initWithDevice:self
                                                                         name:name
                                                                        stage:stage
                                                                  bitcodeData:airData
                                                                   isMetallib:NO
                                                                       isGLIR:YES
                                                            inputsDescription:inputsData
                                                            functionConstants:nullptr]);
}

- (nullable id<MTLFunction>)newFunctionWithGLCoreIR:(void *)ir functionType:(MTLFunctionType)functionType {
    return [self newFunctionWithGLCoreIR:ir inputsDescription:nil functionType:functionType];
}

- (nullable id<MTLFunction>)newFunctionWithGLIR:(void *)ir
                              inputsDescription:(nullable id)inputsDescription
                                   functionType:(MTLFunctionType)functionType {
    return [self newFunctionWithGLCoreIR:ir inputsDescription:inputsDescription functionType:functionType];
}

- (nullable id<MTLFunction>)newFunctionWithGLIR:(void *)ir functionType:(MTLFunctionType)functionType {
    return [self newFunctionWithGLCoreIR:ir inputsDescription:nil functionType:functionType];
}

- (nullable id<MTLFunction>)newFunctionWithGLESIR:(void *)ir
                                inputsDescription:(nullable id)inputsDescription
                                     functionType:(MTLFunctionType)functionType {
    return [self newFunctionWithGLCoreIR:ir inputsDescription:inputsDescription functionType:functionType];
}

- (nullable id<MTLFunction>)newFunctionWithGLESIR:(void *)ir functionType:(MTLFunctionType)functionType {
    return [self newFunctionWithGLCoreIR:ir inputsDescription:nil functionType:functionType];
}

- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                 options:(MTLPipelineOption)options
                              reflection:(MTLAutoreleasedRenderPipelineReflection *_Nullable)reflection
                                   error:(NSError *_Nullable *_Nullable)error {
    if (options == MTLPipelineOptionNone && reflection == nullptr) {
        return [self newRenderPipelineStateWithDescriptor:descriptor error:error];
    }
    NVMTLRenderPipelineState *pso = [[NVMTLRenderPipelineState alloc] initWithDevice:self
                                                                          descriptor:descriptor
                                                                             options:options
                                                                               error:error];
    if (reflection) {
        *reflection = pso ? NVMTLBuildRenderPipelineReflection(self, descriptor, options, pso) : nil;
    }
    return static_cast<id<MTLRenderPipelineState>>(pso);
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    if (!completionHandler) {
        return;
    }
    MTLRenderPipelineDescriptor *descCopy = [descriptor copy];
    dispatch_async(_pipelineCompileQueue, ^{
        @autoreleasepool {
            NSError *err = nil;
            id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descCopy error:&err];
            completionHandler(pso, err);
        }
    });
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                           completionHandler:
                               (MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    if (!completionHandler) {
        return;
    }
    MTLRenderPipelineDescriptor *descCopy = [descriptor copy];
    dispatch_async(_pipelineCompileQueue, ^{
        @autoreleasepool {
            MTLRenderPipelineReflection *reflection = nil;
            NSError *err = nil;
            id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descCopy
                                                                                options:options
                                                                             reflection:&reflection
                                                                                  error:&err];
            completionHandler(pso, reflection, err);
        }
    });
}

- (void)newPrecompiledRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                options:(MTLPipelineOption)options
                                          pipelineCache:(nullable id)pipelineCache
                                      completionHandler:
                                          (MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    (void)pipelineCache;
    [self newRenderPipelineStateWithDescriptor:descriptor options:options completionHandler:completionHandler];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:
                                           (MTLTileRenderPipelineDescriptor *)descriptor
                                                                          error:(NSError *_Nullable *_Nullable)error {
    (void)descriptor;
    if (error) {
        *error = [NSError
            errorWithDomain:MTLLibraryErrorDomain
                       code:MTLLibraryErrorUnsupported
                   userInfo:@{NSLocalizedDescriptionKey : @"Tile render pipelines are not supported on this device"}];
    }
    return nil;
}

- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                               completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    if (!completionHandler) {
        return;
    }
    MTLTileRenderPipelineDescriptor *descCopy = [descriptor copy];
    dispatch_async(_pipelineCompileQueue, ^{
        @autoreleasepool {
            NSError *err = nil;
            id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithTileDescriptor:descCopy error:&err];
            completionHandler(pso, err);
        }
    });
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithMeshDescriptor:
                                           (MTLMeshRenderPipelineDescriptor *)descriptor
                                                                          error:(NSError *_Nullable *_Nullable)error {
    return static_cast<id<MTLRenderPipelineState>>([[NVMTLRenderPipelineState alloc]
        initWithDevice:self
        meshDescriptor:descriptor
               options:MTLPipelineOptionNone
                 error:error]);
}

- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                                  reflection:(MTLAutoreleasedRenderPipelineReflection *_Nullable)reflection
                                       error:(NSError *_Nullable *_Nullable)error {
    id<MTLRenderPipelineState> pso =
        static_cast<id<MTLRenderPipelineState>>([[NVMTLRenderPipelineState alloc] initWithDevice:self
                                                                                  meshDescriptor:descriptor
                                                                                         options:options
                                                                                           error:error]);
    if (reflection) {
        *reflection = nil;
    }
    return pso;
}

- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                               completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    if (!completionHandler) {
        return;
    }
    MTLMeshRenderPipelineDescriptor *descCopy = [descriptor copy];
    dispatch_async(_pipelineCompileQueue, ^{
        @autoreleasepool {
            NSError *err = nil;
            id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithMeshDescriptor:descCopy error:&err];
            completionHandler(pso, err);
        }
    });
}

- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                         options:(MTLPipelineOption)options
                               completionHandler:
                                   (MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    if (!completionHandler) {
        return;
    }
    MTLMeshRenderPipelineDescriptor *descCopy = [descriptor copy];
    dispatch_async(_pipelineCompileQueue, ^{
        @autoreleasepool {
            MTLRenderPipelineReflection *reflection = nil;
            NSError *err = nil;
            id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithMeshDescriptor:descCopy
                                                                                    options:options
                                                                                 reflection:&reflection
                                                                                      error:&err];
            completionHandler(pso, reflection, err);
        }
    });
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                                      error:(NSError *_Nullable *_Nullable)error {
    return static_cast<id<MTLComputePipelineState>>([[NVMTLComputePipelineState alloc] initWithDevice:self
                                                                                             function:computeFunction
                                                                                           descriptor:nil
                                                                                                error:error]);
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                options:(MTLPipelineOption)options
                             reflection:(MTLAutoreleasedComputePipelineReflection *_Nullable)reflection
                                  error:(NSError *_Nullable *_Nullable)error {
    NVMTLComputePipelineState *pso = [[NVMTLComputePipelineState alloc] initWithDevice:self
                                                                              function:computeFunction
                                                                            descriptor:nil
                                                                               options:options
                                                                                 error:error];
    if (reflection) {
        *reflection = pso ? NVMTLBuildComputePipelineReflection(self, computeFunction, options, pso) : nil;
    }
    return static_cast<id<MTLComputePipelineState>>(pso);
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                                        error:(NSError *_Nullable *_Nullable)error {
    return [self newComputePipelineStateWithDescriptor:descriptor
                                               options:MTLPipelineOptionNone
                                            reflection:nil
                                                 error:error];
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                  options:(MTLPipelineOption)options
                               reflection:(MTLAutoreleasedComputePipelineReflection *_Nullable)reflection
                                    error:(NSError *_Nullable *_Nullable)error {
    NVMTLComputePipelineState *pso = [[NVMTLComputePipelineState alloc] initWithDevice:self
                                                                              function:descriptor.computeFunction
                                                                            descriptor:descriptor
                                                                               options:options
                                                                                 error:error];
    if (reflection) {
        *reflection = [pso reflectionWithOptions:options];
    }
    return static_cast<id<MTLComputePipelineState>>(pso);
}

- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                          completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    if (!completionHandler) {
        return;
    }
    dispatch_async(_pipelineCompileQueue, ^{
        @autoreleasepool {
            NSError *err = nil;
            id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction error:&err];
            completionHandler(pso, err);
        }
    });
}

- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                    options:(MTLPipelineOption)options
                          completionHandler:
                              (MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    if (!completionHandler) {
        return;
    }
    dispatch_async(_pipelineCompileQueue, ^{
        @autoreleasepool {
            MTLComputePipelineReflection *reflection = nil;
            NSError *err = nil;
            id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction
                                                                                options:options
                                                                             reflection:&reflection
                                                                                  error:&err];
            completionHandler(pso, reflection, err);
        }
    });
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    if (!completionHandler) {
        return;
    }
    MTLComputePipelineDescriptor *descCopy = [descriptor copy];
    dispatch_async(_pipelineCompileQueue, ^{
        @autoreleasepool {
            NSError *err = nil;
            id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descCopy error:&err];
            completionHandler(pso, err);
        }
    });
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                      options:(MTLPipelineOption)options
                            completionHandler:
                                (MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    if (!completionHandler) {
        return;
    }
    MTLComputePipelineDescriptor *descCopy = [descriptor copy];
    dispatch_async(_pipelineCompileQueue, ^{
        @autoreleasepool {
            MTLComputePipelineReflection *reflection = nil;
            NSError *err = nil;
            id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descCopy
                                                                                  options:options
                                                                               reflection:&reflection
                                                                                    error:&err];
            completionHandler(pso, reflection, err);
        }
    });
}

- (void)newPrecompiledComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                 options:(MTLPipelineOption)options
                                           pipelineCache:(nullable id)pipelineCache
                                       completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)
                                                             completionHandler {
    (void)pipelineCache;
    [self newComputePipelineStateWithDescriptor:descriptor options:options completionHandler:completionHandler];
}

#if defined(__MAC_26_0)
- (MTLSizeAndAlign)tensorSizeAndAlignWithDescriptor:(MTLTensorDescriptor *)descriptor API_AVAILABLE(macos(26.0)) {
    return NVMTLTensorSizeAndAlign(self, descriptor);
}

- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor
                                            error:(NSError *_Nullable *_Nullable)error API_AVAILABLE(macos(26.0)) {
    return NVMTLCreateTensorFromDevice(self, descriptor, error);
}

- (nullable id<MTL4CommandQueue>)newMTL4CommandQueue API_AVAILABLE(macos(26.0)) {
    return NVMTL4CreateCommandQueue(self, nil, nullptr);
}

- (nullable id<MTL4CommandQueue>)newMTL4CommandQueueWithDescriptor:(MTL4CommandQueueDescriptor *)descriptor
                                                             error:(NSError *_Nullable *_Nullable)error
    API_AVAILABLE(macos(26.0)) {
    return NVMTL4CreateCommandQueue(self, descriptor, error);
}

- (nullable id<MTL4CommandAllocator>)newCommandAllocator API_AVAILABLE(macos(26.0)) {
    return NVMTL4CreateCommandAllocator(self, nil, nullptr);
}

- (nullable id<MTL4CommandAllocator>)newCommandAllocatorWithDescriptor:(MTL4CommandAllocatorDescriptor *)descriptor
                                                                 error:(NSError *_Nullable *_Nullable)error
    API_AVAILABLE(macos(26.0)) {
    return NVMTL4CreateCommandAllocator(self, descriptor, error);
}

- (nullable id<MTL4CommandBuffer>)newCommandBuffer API_AVAILABLE(macos(26.0)) {
    return NVMTL4CreateCommandBuffer(self);
}

- (nullable id<MTL4ArgumentTable>)newArgumentTableWithDescriptor:(MTL4ArgumentTableDescriptor *)descriptor
                                                           error:(NSError *_Nullable *_Nullable)error
    API_AVAILABLE(macos(26.0)) {
    return NVMTL4CreateArgumentTable(self, descriptor, error);
}

- (nullable id<MTL4Compiler>)newCompilerWithDescriptor:(MTL4CompilerDescriptor *)descriptor
                                                 error:(NSError *_Nullable *_Nullable)error API_AVAILABLE(macos(26.0)) {
    return NVMTL4CreateCompiler(self, descriptor, error);
}

- (nullable id<MTL4CounterHeap>)newCounterHeapWithDescriptor:(MTL4CounterHeapDescriptor *)descriptor
                                                       error:(NSError *_Nullable *_Nullable)error
    API_AVAILABLE(macos(26.0)) {
    return NVMTL4CreateCounterHeap(self, descriptor, error);
}

- (NSUInteger)sizeOfCounterHeapEntry:(MTL4CounterHeapType)type API_AVAILABLE(macos(26.0)) {
    return NVMTL4SizeOfCounterHeapEntry(type);
}

- (nullable id<MTL4Archive>)newArchiveWithURL:(NSURL *)url
                                        error:(NSError *_Nullable *_Nullable)error API_AVAILABLE(macos(26.0)) {
    return NVMTL4CreateArchive(self, url, error);
}

- (id<MTL4PipelineDataSetSerializer>)newPipelineDataSetSerializerWithDescriptor:
    (MTL4PipelineDataSetSerializerDescriptor *)descriptor API_AVAILABLE(macos(26.0)) {
    return NVMTL4CreatePipelineDataSetSerializer(self, descriptor);
}

- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function
    API_AVAILABLE(macos(26.0)) {
    return NVMTL4FunctionHandleForBinaryFunction(self, function);
}
#endif

- (void)setNeedsCustomBorderColorSamplers:(BOOL)needs {
    (void)needs;
}

@end
