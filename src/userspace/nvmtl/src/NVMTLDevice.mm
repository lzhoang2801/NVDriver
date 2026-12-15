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
#include <dlfcn.h>
#include <objc/runtime.h>
#include <sys/stat.h>
#include <time.h>

static Class nvmtl_webkit_preferences_class;
static id nvmtl_webkit_video_feature;
static const void *nvmtl_webkit_video_key;
static id nvmtl_webkit_vp9_feature;
static const void *nvmtl_webkit_vp9_key;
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
    const BOOL video = !videoOption || strcmp(videoOption, "0") != 0;
    const BOOL vp9 = enableVp9 && (!vp9Option || strcmp(vp9Option, "0") != 0);
    if (!video && !vp9) {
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
    }
    if (!feature && !vp9Feature) {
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
    if ((feature && !key) || (vp9Feature && !vp9Key)) {
        if (key) {
            release(key);
        }
        if (vp9Key) {
            release(vp9Key);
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
        dlclose(webkit);
        return;
    }
    nvmtl_webkit_preferences_class = preferences;
    nvmtl_webkit_video_feature = feature;
    nvmtl_webkit_video_key = key;
    nvmtl_webkit_vp9_feature = vp9Feature;
    nvmtl_webkit_vp9_key = vp9Key;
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

static constexpr uint32_t kTicPoolCapacity = 61440u;
static constexpr uint32_t kTscPoolCapacity = 3840u;
static constexpr size_t kZeroPageOffset = 0x00000000u;
static constexpr size_t kDrawCb0Offset = 0x00001000u;
static constexpr size_t kTicPoolOffset = 0x00002000u;
static constexpr size_t kTscPoolOffset = 0x001E2000u;
static constexpr size_t kDescPoolBytes = 0x00200000u;
static constexpr size_t kShaderSlabSize = 0x01000000u;
static constexpr size_t kTransientSlabBytes = 0x00100000u;
static constexpr size_t kTransientBar1SlabBytes = 0x00040000u;
// Retain one upload slab per side of a copy and shader pair only after both have been used.
static constexpr size_t kIdleBar1Bytes = 2u * kTransientBar1SlabBytes;
static constexpr size_t kTransientBar1MaxSlabBytes = 0x00400000u;
static constexpr size_t kTransientPoolMaxBytes = 0x04000000u;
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

static void publishDescriptor(std::atomic<uint64_t> &generation) {
    // Drain WC stores before another thread observes the new descriptor generation.
    __builtin_ia32_sfence();
    generation.fetch_add(1u, std::memory_order_release);
}

static CFTypeRef copyIORegProperty(io_service_t port, CFStringRef key) {
    CFTypeRef val = IORegistryEntryCreateCFProperty(port, key, kCFAllocatorDefault, 0);
    if (val)
        return val;
    CFTypeRef mirror = IORegistryEntryCreateCFProperty(port, CFSTR("NVCLASS"), kCFAllocatorDefault, 0);
    if (!mirror)
        return nullptr;
    if (CFGetTypeID(mirror) == CFDictionaryGetTypeID()) {
        val = CFDictionaryGetValue(static_cast<CFDictionaryRef>(mirror), key);
        if (val)
            CFRetain(val);
    }
    CFRelease(mirror);
    return val;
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
}

struct NVMTLComputeUpload {
    NSData *code;
    NVMTLShaderCodeSlice slice;

    bool matches(const NVAirShaderResult &result) const {
        return slice.valid &&
               slice.totalSize == result.code_size &&
               slice.numGprs == result.num_gprs &&
               slice.smemSize == result.smem_size &&
               !memcmp(slice.localSize, result.local_size, sizeof(slice.localSize)) &&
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
    id _architecture;
    id _targetDeviceArchitecture;
    BOOL _metalAssertionsEnabled;
    bool _staticBar1;
    uint64_t _bar1WcRingCap;
    std::atomic<uint64_t> _internalBar1Bytes;
    BOOL _compressionSupported;
    std::atomic<bool> _descPoolReady;
    io_service_t _acceleratorPort;
    io_service_t _displayStatePort;
    NVMTLBuffer *_statusPageBuffer;
    const NVSharedStatusPage *_statusPage;

    NVMTLBuffer *_descriptorBuffer;
    uint8_t *_descriptorCpu;
    uint64_t _descriptorGpu;

    std::mutex _poolLock;
    uint32_t _icbSlmBytesPerLane;
    uint32_t _icbCrsBytesPerWarp;
    std::vector<uint32_t> _freeTicSlots;
    uint32_t _nextTicSlot;
    std::vector<uint32_t> _freeTscSlots;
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
    std::atomic<uint64_t> _shaderSlabGeneration;
    uint32_t _linearClampTscSlot;
    std::mutex _transientPoolLock;
    NSMutableArray<NVMTLBuffer *> *_freeTransientSlabs;
    size_t _freeTransientBytes;
    size_t _freeBar1TransientBytes;
    std::mutex _builtinLock;
    NVMTLShaderCodeSlice _builtinSlices[10];
    NVMTLComputeUpload _recentUploads[8];
    size_t _nextUpload;
    NVAirShaderResult *_builtinIndirectPrepResult;
    NVAirShaderResult *_builtinIcbComputePrepResult;
    NVAirShaderResult *_builtinIcbRenderPrepResult;
    NVAirShaderResult *_builtinBufferCopyResult;
    NVAirShaderResult *_builtinBufferFillResult;
    NSMutableArray<NVMTLBuffer *> *_persistentSlabs;
    NVMTLBuffer *_activePersistentSlab;
    uint8_t *_persistentCpu;
    uint64_t _persistentGpu;
    size_t _persistentCap;
    size_t _persistentCursor;
    NVMTLCompiler *_compiler;
    id _indirectArgumentBufferDecodingData;
    NSArray<id<MTLCounterSet>> *_counterSets;
    std::mutex _tsCalibLock;
    BOOL _tsCalibrated;
    uint64_t _tsCpuBaseNs;
    uint64_t _tsGpuBaseNs;
    std::atomic<bool> _dirtyRingReady;
    std::mutex _dirtyRingLock;
    std::atomic<uint32_t> _inFlightCommandBuffers;
}

+ (void)load {
    attachRuntimeMetalProtocols();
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
    _displayStatePort = IO_OBJECT_NULL;
    _statusPageBuffer = nil;
    _statusPage = nullptr;
    if (acceleratorPort != IO_OBJECT_NULL) {
        IOObjectRetain(acceleratorPort);
        _acceleratorPort = acceleratorPort;
        io_service_t parent = IO_OBJECT_NULL;
        if (IORegistryEntryGetParentEntry(acceleratorPort, kIOServicePlane, &parent) == KERN_SUCCESS &&
            parent != IO_OBJECT_NULL) {
            _displayStatePort = parent;
        } else {
            IOObjectRetain(acceleratorPort);
            _displayStatePort = acceleratorPort;
        }
    }
    _staticBar1 = readIORegU64(_displayStatePort, CFSTR("NVBar1StaticBytes"), 0u) != 0u ||
                  readIORegU64(_acceleratorPort, CFSTR("NVBar1StaticBytes"), 0u) != 0u;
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
        id archObj = [[archCls alloc] init];
        if (archObj) {
            Ivar nameIv = class_getInstanceVariable(archCls, "_name");
            if (nameIv) {
                NSString *archName = [NSString stringWithFormat:@"nvidia_sm%u", _hwInfo.sm];
                object_setIvar(archObj, nameIv, archName);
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

    // Skip disk shader cache creation for system daemons rooted at /var/empty (e.g. WindowServer).
    NSString *homeDir = NSHomeDirectory();
    if (homeDir && ![homeDir hasPrefix:@"/var/empty"] && ![homeDir hasPrefix:@"/private/var/empty"]) {
        NSString *cachesDir = nil;
        NSArray<NSString *> *paths = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
        if (paths.count > 0) {
            cachesDir = [paths[0] stringByAppendingPathComponent:@"com.lzhoang2801.NVMTLDriver"];
        } else {
            cachesDir = [NSTemporaryDirectory() stringByAppendingPathComponent:@"com.lzhoang2801.NVMTLDriver"];
        }
        if (cachesDir) {
            NSFileManager *fm = [NSFileManager defaultManager];
            if ([fm createDirectoryAtPath:cachesDir withIntermediateDirectories:YES attributes:nil error:nil] &&
                [fm isWritableFileAtPath:cachesDir]) {
                _cacheDir = cachesDir.UTF8String;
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
    _inFlightCommandBuffers.store(0u, std::memory_order_relaxed);
    _fenceSemBuffer = nil;
    _fenceSemCpu = nullptr;
    _fenceSemGpu = 0u;
    _nextFenceSemSlot = 0u;
    _pipelineCompileQueue = dispatch_queue_create("com.lzhoang2801.nvmtl.pipelineCompile", DISPATCH_QUEUE_CONCURRENT);
    _shaderSlabGeneration.store(0u, std::memory_order_relaxed);
    _ticPoolGeneration.store(1u, std::memory_order_relaxed);
    _tscPoolGeneration.store(1u, std::memory_order_relaxed);
    _freeTransientSlabs = [[NSMutableArray alloc] initWithCapacity:16];
    _freeTransientBytes = 0u;
    _freeBar1TransientBytes = 0u;
    memset(_builtinSlices, 0, sizeof(_builtinSlices));
    _builtinIndirectPrepResult = nullptr;
    _builtinIcbComputePrepResult = nullptr;
    _builtinIcbRenderPrepResult = nullptr;
    _builtinBufferCopyResult = nullptr;
    _builtinBufferFillResult = nullptr;
    _dirtyRingReady.store(false, std::memory_order_relaxed);

    NVMTLBuffer *statusBuf = [[NVMTLBuffer alloc] initStatusPageWithDevice:self];
    if (statusBuf && statusBuf.statusPagePtr != nullptr) {
        _statusPageBuffer = statusBuf;
        _statusPage = statusBuf.statusPagePtr;
    }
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
    _statusPage = nullptr;
    _statusPageBuffer = nil;
    _shaderUploadQueue = nil;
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
    if (_airCompiler) {
        nvair_compiler_destroy(_airCompiler);
        _airCompiler = nullptr;
    }
    if (_acceleratorPort != IO_OBJECT_NULL) {
        IOObjectRelease(_acceleratorPort);
        _acceleratorPort = IO_OBJECT_NULL;
    }
    if (_displayStatePort != IO_OBJECT_NULL) {
        IOObjectRelease(_displayStatePort);
        _displayStatePort = IO_OBJECT_NULL;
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
    return (_acceleratorPort != IO_OBJECT_NULL) ? readIORegU32(_acceleratorPort, CFSTR("NVChannelResetGen"), 0u) : 0u;
}
- (uint64_t)bar1WcRingCap {
    return _bar1WcRingCap;
}
- (BOOL)compressionSupported {
    return _compressionSupported;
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

- (uint32_t)allocTicSlotWithDescriptor:(const NVMTLTicDesc *)tic {
    if (!tic) {
        return 0u;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    if (![self ensureDescriptorPoolLocked] || !_descriptorCpu) {
        return 0u;
    }
    uint32_t slot = 0u;
    if (!_freeTicSlots.empty()) {
        slot = _freeTicSlots.back();
        _freeTicSlots.pop_back();
    } else if (_nextTicSlot < kTicPoolCapacity) {
        slot = _nextTicSlot++;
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
    std::lock_guard<std::mutex> lock(_poolLock);
    _freeTicSlots.push_back(slot);
}

- (uint32_t)allocTscSlotLocked:(const NVMTLTscDesc *)tsc {
    if (!tsc || !_descriptorCpu) {
        return 0u;
    }
    uint32_t slot = 0u;
    if (!_freeTscSlots.empty()) {
        slot = _freeTscSlots.back();
        _freeTscSlots.pop_back();
    } else if (_nextTscSlot < kTscPoolCapacity) {
        slot = _nextTscSlot++;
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
    std::lock_guard<std::mutex> lock(_poolLock);
    _freeTscSlots.push_back(slot);
}

static NVMTLAddressMode mapAirInlineAddressMode(uint8_t mode) {
    switch (mode) {
    case 0u:
        return NVMTL_ADDR_CLAMP_TO_BORDER;
    case 1u:
        return NVMTL_ADDR_CLAMP_TO_EDGE;
    case 2u:
        return NVMTL_ADDR_REPEAT;
    case 3u:
        return NVMTL_ADDR_MIRROR_REPEAT;
    case 4u:
        return NVMTL_ADDR_MIRROR_CLAMP_TO_EDGE;
    default:
        return NVMTL_ADDR_CLAMP_TO_EDGE;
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
    sd.addr_u = mapAirInlineAddressMode(desc->addr_u);
    sd.addr_v = mapAirInlineAddressMode(desc->addr_v);
    sd.addr_w = mapAirInlineAddressMode(desc->addr_w);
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

static bool copySurfaceRows(IOSurfaceRef surface,
                            NSUInteger plane,
                            uint8_t *stage,
                            size_t pitch,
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
            uint8_t *mapped = base + row * pitch;
            uint8_t *staged = stage + row * pitch;
            memcpy(toSurface ? mapped : staged, toSurface ? staged : mapped, rowBytes);
        }
    }
    return IOSurfaceUnlock(surface, flags, nullptr) == kIOReturnSuccess && base;
}

- (BOOL)syncVramIOSurfaceTexture:(NVMTLTexture *)tex toSysmem:(BOOL)toSysmem {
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
    const size_t totalBytes = surfPitch * layout->height;
    const size_t rowBytes = layout->width * bpp;

    NVMTLBuffer *stage = [[NVMTLBuffer alloc] initWithDevice:self
                                                      length:totalBytes
                                                     options:MTLResourceStorageModeShared
                                                       bytes:nullptr
                                                      noCopy:NO
                                                 deallocator:nil];
    if (!stage || ![stage contents] || [stage gpuAddress] == 0u) {
        return NO;
    }

    uint8_t *staged = static_cast<uint8_t *>([stage contents]);
    if (!toSysmem && !copySurfaceRows(surf, plane, staged, surfPitch, rowBytes, layout->height, false)) {
        return NO;
    }

    std::lock_guard<std::mutex> uploadLock(_shaderUploadLock);
    if (!_shaderUploadQueue) {
        _shaderUploadQueue = [[NVMTLCommandQueue alloc] initAsyncCopyQueueWithDevice:self maxCommandBufferCount:64u];
        if (!_shaderUploadQueue) {
            return NO;
        }
    }
    id<MTLCommandBuffer> cb = [_shaderUploadQueue commandBuffer];
    id<MTLBlitCommandEncoder> blit = cb ? [cb blitCommandEncoder] : nil;
    if (!cb || !blit) {
        return NO;
    }
    if (toSysmem) {
        [blit copyFromTexture:static_cast<id<MTLTexture>>(tex)
                         sourceSlice:0u
                         sourceLevel:0u
                        sourceOrigin:MTLOriginMake(0u, 0u, 0u)
                          sourceSize:MTLSizeMake(layout->width, layout->height, 1u)
                            toBuffer:static_cast<id<MTLBuffer>>(stage)
                   destinationOffset:0u
              destinationBytesPerRow:surfPitch
            destinationBytesPerImage:totalBytes];
    } else {
        [blit copyFromBuffer:static_cast<id<MTLBuffer>>(stage)
                   sourceOffset:0u
              sourceBytesPerRow:surfPitch
            sourceBytesPerImage:totalBytes
                     sourceSize:MTLSizeMake(layout->width, layout->height, 1u)
                      toTexture:static_cast<id<MTLTexture>>(tex)
               destinationSlice:0u
               destinationLevel:0u
              destinationOrigin:MTLOriginMake(0u, 0u, 0u)];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    if (cb.status != MTLCommandBufferStatusCompleted || cb.error) {
        return NO;
    }
    return !toSysmem || copySurfaceRows(surf, plane, staged, surfPitch, rowBytes, layout->height, true);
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
    const bool standalone =
        !includeSph && result->stage == NVAIR_STAGE_COMPUTE && !result->rodata_size && result->code_size <= 64u * 1024u;

    {
        std::lock_guard<std::mutex> lock(_poolLock);
        if (standalone) {
            for (const auto &upload : _recentUploads) {
                if (upload.matches(*result)) {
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
    if (standalone) {
        NSData *code = [[NSData alloc] initWithBytes:result->code length:result->code_size];
        if (code) {
            std::lock_guard<std::mutex> lock(_poolLock);
            auto &upload = _recentUploads[_nextUpload];
            upload.code = code;
            upload.slice = slice;
            _nextUpload = (_nextUpload + 1u) % std::size(_recentUploads);
        }
    }
    return slice;
}

- (NVMTLShaderCodeSlice)builtinShaderSlice:(NVAirBuiltinShader)kind {
    const uint32_t idx = static_cast<uint32_t>(kind);
    if (idx >= 10u || !_airCompiler) {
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
                             kind == NVAIR_BUILTIN_BUFFER_FILL_CS);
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

- (void)recycleTransientSlabLocked:(NVMTLBuffer *)slab {
    const NSUInteger bytes = slab.length;
    if (!bytes || bytes > kTransientBar1MaxSlabBytes) {
        return;
    }
    const bool local = slab.isBar1Vram;
    if (local && !_staticBar1 && !_inFlightCommandBuffers.load(std::memory_order_acquire)) {
        return;
    }
    size_t &used = local ? _freeBar1TransientBytes : _freeTransientBytes;
    if (bytes <= kTransientPoolMaxBytes - used) {
        [_freeTransientSlabs addObject:slab];
        used += bytes;
    }
}

- (void)recycleTransientSlab:(nullable NVMTLBuffer *)slab {
    if (slab) {
        std::lock_guard<std::mutex> lock(_transientPoolLock);
        [self recycleTransientSlabLocked:slab];
    }
}

- (void)recycleTransientSlabs:(NSArray<NVMTLBuffer *> *)slabs {
    std::lock_guard<std::mutex> lock(_transientPoolLock);
    for (NVMTLBuffer *slab in slabs) {
        [self recycleTransientSlabLocked:slab];
    }
}

- (void)commandBufferDidCommit {
    _inFlightCommandBuffers.fetch_add(1u, std::memory_order_acq_rel);
}

- (void)commandBufferDidComplete {
    const uint32_t prev = _inFlightCommandBuffers.fetch_sub(1u, std::memory_order_acq_rel);
    if (prev != 1u || _staticBar1) {
        return;
    }
    NSMutableArray<NVMTLBuffer *> *evicted = nil;
    {
        std::lock_guard<std::mutex> lock(_transientPoolLock);
        if (_freeBar1TransientBytes <= kTransientBar1SlabBytes ||
            _inFlightCommandBuffers.load(std::memory_order_acquire)) {
            return;
        }
        size_t kept = 0u;
        for (NSUInteger i = _freeTransientSlabs.count; i > 0u; --i) {
            NVMTLBuffer *slab = _freeTransientSlabs[i - 1u];
            if (slab.isBar1Vram) {
                if (kept < kIdleBar1Bytes && slab.length == kTransientBar1SlabBytes) {
                    kept += kTransientBar1SlabBytes;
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
    [evicted removeAllObjects];
    evicted = nil;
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
    return NO;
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
- (BOOL)isLowPower {
    return NO;
}
- (BOOL)isHeadless {
    if (_statusPage != nullptr) {
        return (__atomic_load_n(&_statusPage->displayConnectedMask, __ATOMIC_ACQUIRE) == 0u) ? YES : NO;
    }
    return (readIORegU32(_displayStatePort, CFSTR("NVDisplayConnectedMask"), 0u) == 0u) ? YES : NO;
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
- (NSUInteger)gpuCoreCount {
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
    return 256u;
}
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format {
    (void)format;
    return 16u;
}
- (NSUInteger)linearTextureAlignmentBytes {
    return 256u;
}
- (NSUInteger)deviceLinearTextureAlignmentBytes {
    return 256u;
}
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes {
    return 256u;
}
- (NSUInteger)iosurfaceTextureAlignmentBytes {
    return 32u;
}
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes {
    return 32u;
}
- (uint64_t)recommendedMaxWorkingSetSize {
    const uint64_t total = _hwInfo.vram_bytes;
    static constexpr uint64_t kMinReserve = 512ull << 20;
    static constexpr uint64_t kGranularity = 64ull << 20;
    const uint64_t reserve = (total / 6ull > kMinReserve) ? (total / 6ull) : kMinReserve;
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
    switch (static_cast<NSInteger>(gpuFamily)) {
    case MTLGPUFamilyCommon1:
    case MTLGPUFamilyCommon2:
    case MTLGPUFamilyCommon3:
    case 2001: // MTLGPUFamilyMac1
    case MTLGPUFamilyMac2:
    case MTLGPUFamilyMetal3:
        return YES;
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

- (nullable id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    return static_cast<id<MTLCommandQueue>>([[NVMTLCommandQueue alloc]
               initWithDevice:self
        maxCommandBufferCount:(maxCommandBufferCount ? maxCommandBufferCount : 64u)]);
}

- (nullable id<MTLCommandQueue>)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor *)descriptor
    API_AVAILABLE(macos(15.0)) {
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

- (nullable id<MTLBuffer>)newOwnedBufferWithLength:(NSUInteger)length
                                           options:(MTLResourceOptions)options
                                             bytes:(nullable const void *)pointer {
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

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    return static_cast<id<MTLTexture>>([[NVMTLTexture alloc] initWithDevice:self descriptor:descriptor]);
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          iosurface:(IOSurfaceRef)iosurface
                                              plane:(NSUInteger)plane {
    return static_cast<id<MTLTexture>>([[NVMTLTexture alloc] initWithDevice:self
                                                                 descriptor:descriptor
                                                                  iosurface:iosurface
                                                                      plane:plane]);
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

- (nullable id<MTLFence>)newFence {
    return static_cast<id<MTLFence>>([[NVMTLFence alloc] initWithDevice:self]);
}

- (nullable NSArray<id<MTLCounterSet>> *)counterSets {
    std::lock_guard<std::mutex> lock(_tsCalibLock);
    if (!_counterSets) {
        NVMTLCounter *tsCounter = [[NVMTLCounter alloc] initWithName:MTLCommonCounterTimestamp];
        NVMTLCounterSet *tsSet = [[NVMTLCounterSet alloc] initWithName:MTLCommonCounterSetTimestamp
                                                              counters:@[ static_cast<id<MTLCounter>>(tsCounter) ]];
        _counterSets = @[ static_cast<id<MTLCounterSet>>(tsSet) ];
    }
    return _counterSets;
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
    return static_cast<id<MTLCounterSampleBuffer>>([[NVMTLCounterSampleBuffer alloc] initWithDevice:self
                                                                                         descriptor:descriptor
                                                                                              error:error]);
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
            if (!_counterSets) {
                NVMTLCounter *tsCounter = [[NVMTLCounter alloc] initWithName:MTLCommonCounterTimestamp];
                NVMTLCounterSet *tsSet =
                    [[NVMTLCounterSet alloc] initWithName:MTLCommonCounterSetTimestamp
                                                 counters:@[ static_cast<id<MTLCounter>>(tsCounter) ]];
                _counterSets = @[ static_cast<id<MTLCounterSet>>(tsSet) ];
            }
            desc.counterSet = _counterSets.firstObject;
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

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                                      error:(NSError *_Nullable *_Nullable)error {
    return static_cast<id<MTLRenderPipelineState>>([[NVMTLRenderPipelineState alloc]
        initWithDevice:self
            descriptor:descriptor
               options:MTLPipelineOptionNone
                 error:error]);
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

@end
