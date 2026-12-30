//
// NVMTLDevice.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "NVMTLReflection.hpp"
#import <IOKit/IOKitKeys.h>
#import <objc/message.h>

#include "../../../NVGpuCapabilities.h"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <memory>
#include <string_view>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static constexpr uint32_t kTicPoolCapacity = 61440u;
static constexpr uint32_t kTscPoolCapacity = 3840u;
static constexpr size_t kZeroPageOffset = 0x00000000u;
static constexpr size_t kDrawCb0Offset = 0x00001000u;
static constexpr size_t kTicPoolOffset = 0x00002000u;
static constexpr size_t kTscPoolOffset = 0x001E2000u;
static constexpr size_t kDescPoolBytes = 0x00200000u;
static constexpr size_t kShaderSlabSize = 0x01000000u;
static constexpr uint64_t kRebarWcRingMinBytes = 512ull * 1024ull * 1024ull;
static constexpr size_t kTransientSlabBytes = 0x00100000u;
static constexpr size_t kTransientBar1SlabBytes = 0x00040000u;
static constexpr size_t kIdleBar1Bytes = 2u * kTransientBar1SlabBytes;
static constexpr size_t kActiveBar1PoolBytes = 8u * 1024u * 1024u;
static constexpr size_t kTransientBar1MaxSlabBytes = 0x00400000u;
static constexpr size_t kTransientPoolMaxBytes = 0x04000000u;
static constexpr size_t kVramSlabAlignment = 64u * 1024u;
static constexpr NSUInteger kSupportedFPConfig = 0x7eu;
static constexpr uint32_t kGpuCompilerCpuType = 0x100004Eu;
static constexpr size_t kDirtyRingReadOffset = 0x38u;
static constexpr size_t kDirtyRingWriteOffset = 0x40u;
static constexpr uint32_t kFirstDirtyOpcode = UINT8_MAX;
static constexpr NSUInteger kLinearTextureAlignment = 256u;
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

enum class GPUSelectionPolicy { Default, PreferRemovable, AvoidRemovable };

static GPUSelectionPolicy gpuSelectionPolicy() {
    static GPUSelectionPolicy policy = GPUSelectionPolicy::Default;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *process = getprogname();
        if (!process || !std::strcmp(process, "WindowServer"))
            return;

        using CopyPolicies = CFDictionaryRef (*)();
        auto copyPolicies = reinterpret_cast<CopyPolicies>(dlsym(RTLD_DEFAULT, "IOSurfaceCopyGPUPolicies"));
        if (!copyPolicies)
            return;
        NSDictionary *policies = CFBridgingRelease(copyPolicies());
        if (![policies isKindOfClass:[NSDictionary class]])
            return;
        id value = policies[@"GPUSelectionPolicy"];
        if ([@"preferRemovable" isEqual:value])
            policy = GPUSelectionPolicy::PreferRemovable;
        else if ([@"avoidRemovable" isEqual:value])
            policy = GPUSelectionPolicy::AvoidRemovable;
    });
    return policy;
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

static std::string shaderCacheDirectory() {
    char path[PATH_MAX];
    const size_t size = confstr(_CS_DARWIN_USER_CACHE_DIR, path, sizeof(path));
    if (size <= 1 || size > sizeof(path))
        return {};
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *root = [fm stringWithFileSystemRepresentation:path length:size - 1];
    if (!root.isAbsolutePath)
        return {};
    auto prepare = [fm](NSString *parent) -> std::string {
        NSString *dir = [parent stringByAppendingPathComponent:@"com.lzhoang2801.NVMTLDriver"];
        if (![fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil] ||
            ![fm isWritableFileAtPath:dir])
            return {};
        const char *name = dir.fileSystemRepresentation;
        return name ? name : "";
    };
    auto shared = prepare(root);
    if (!shared.empty())
        return shared;

    // Some sandboxed helpers can write only beneath their bundle identifier.
    NSString *identifier = NSBundle.mainBundle.bundleIdentifier;
    if (!identifier.length ||
        [identifier containsString:@"/"] ||
        [identifier isEqualToString:@"."] ||
        [identifier isEqualToString:@".."])
        return {};
    return prepare([root stringByAppendingPathComponent:identifier]);
}

// Work around a macOS 26+ QuartzCore partial-backdrop capture bug when a
// CABackdropLayer uses a fractional scale (e.g. Dock scale=0.5 on 1x displays or
// scale=0.25 on 2x displays). CA::OGL::capture_backdrop rounds odd dirty-rect edges
// outward to floor(x*scale)/scale and ceil(x*scale)/scale when updating the persistent
// backdrop cache without expanding the preceding framebuffer redraw, so the bilinear
// copy blends 1 px of stale foreground outside the update rect into the blur pyramid
// and leaves persistent streaks across glass surfaces. Setting CA_BACKDROP_SCALE
// (debug value index 3, reciprocal integer divisor) to 1 keeps backdrop captures 1:1
// while preserving partial backdrop caching and the half-resolution blur pyramid.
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
    if (os.majorVersion < 26) {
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

struct NVMTLShaderRange {
    __unsafe_unretained NVMTLBuffer *slab;
    size_t offset;
    size_t size;
    BOOL isPrivate;
};

struct NVMTLShaderUpload {
    uint64_t generation;
    size_t hash;
    NVAirStage stage;
    uint8_t sm;
    bool sph;
    bool gs;
    uint32_t rodataSize;
    std::vector<uint8_t> image;
    NVMTLShaderCodeSlice slice {};
    NSError *error = nil;
    std::condition_variable completed;
    bool copied = false;
    bool done = false;
};

static NVMTLShaderCodeSlice shaderUploadFailure(NSError **error, NVAirStatus status, NSString *reason) {
    if (error)
        *error = [NSError errorWithDomain:@"NVMTLDriver" code:status userInfo:@ {NSLocalizedDescriptionKey : reason}];
    return {};
}

static NSError *shaderCopyError(NSString *reason, NSError *cause = nil) {
    NSDictionary *info = cause ? @ {
        NSLocalizedDescriptionKey : [reason stringByAppendingFormat:@" (%@)", cause.localizedDescription],
        NSUnderlyingErrorKey : cause
    }
                               : @ {NSLocalizedDescriptionKey : reason};
    return [NSError errorWithDomain:MTLCommandBufferErrorDomain code:MTLCommandBufferErrorInternal userInfo:info];
}

@protocol NVMTLDynamicLibraryDescriptorSPI <NSObject>
@property(nonatomic, readonly) id<MTLLibrary> library;
@property(nonatomic, readonly) NSURL *url;
@end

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
    BOOL _policyPreferRemovable;
    bool _staticBar1;
    uint64_t _bar1WcRingCap;
    std::atomic<uint64_t> _internalBar1Bytes;
    std::atomic<uint64_t> _managedBar1Bytes;
    BOOL _compressionSupported;
    std::atomic<bool> _descPoolReady;
    io_service_t _acceleratorPort;
    NVMTLBuffer *_statusPageBuffer;
    const NVSharedStatusPage *_statusPage;

    NVMTLBuffer *_descriptorBuffer;
    uint8_t *_descriptorCpu;
    uint64_t _descriptorGpu;

    std::mutex _poolLock;
    uint32_t _renderSlmBytesPerLane;
    uint32_t _renderCrsBytesPerWarp;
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
    NVMTLFenceOrder _fenceOrder;
    NVMTLBuffer *_fenceSemBuffer;
    uint32_t *_fenceSemCpu;
    uint64_t _fenceSemGpu;
    uint32_t _nextFenceSemSlot;
    std::vector<uint32_t> _freeFenceSemSlots;
    dispatch_queue_t _pipelineCompileQueue;
    NSMutableArray<NVMTLBuffer *> *_shaderSlabs;
    NVMTLBuffer *_activeShaderSlab;
    std::vector<NVMTLShaderRange> _freeShaderRanges;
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
    uint64_t _bar1TrimDeadline;
    bool _bar1TrimScheduled;
    std::mutex _builtinLock;
    NVMTLShaderCodeSlice _builtinSlices[NVAIR_BUILTIN_COUNT];
    std::shared_ptr<NVMTLShaderUpload> _recentUploads[8];
    std::vector<std::shared_ptr<NVMTLShaderUpload>> _pendingUploads;
#ifdef DEBUG
    bool _captureShaderUploads;
    uint64_t _uploadHits;
    uint64_t _uploadJoins;
    uint64_t _uploadFailures;
#endif
    size_t _nextUpload;
    NVAirShaderResult *_builtinIndirectPrepResult;
    NVAirShaderResult *_builtinIcbComputePrepResult;
    NVAirShaderResult *_builtinIcbRenderPrepResult;
    NVAirShaderResult *_builtinBufferCopyResult;
    NVAirShaderResult *_builtinBufferFillResult;
    NSMutableArray<NVMTLBuffer *> *_renderTemplateSlabs;
    NSMutableArray<NVMTLBuffer *> *_computeTemplateSlabs;
    size_t _renderTemplateCursor;
    size_t _computeTemplateCursor;
    NVMTLCompiler *_compiler;
    id _indirectArgumentBufferDecodingData;
    NSArray<id<MTLCounterSet>> *_counterSets;
    std::mutex _tsCalibLock;
    BOOL _tsCalibrated;
    uint64_t _tsGeneration;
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

    const GPUSelectionPolicy policy = gpuSelectionPolicy();
    if (policy == GPUSelectionPolicy::AvoidRemovable && [self isHeadless])
        return nil;
    // Super uses isRemovable during initialization to determine the physical GPU location.
    _policyPreferRemovable = policy == GPUSelectionPolicy::PreferRemovable;

    (void)nvmtl_get_abi();

    uint32_t sm = readIORegU32(acceleratorPort, CFSTR("NVSMVersion"), 0u);
    uint32_t chipset = readIORegU32(acceleratorPort, CFSTR("NVChipset"), 0u);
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
    if (acceleratorPort != IO_OBJECT_NULL) {
        IOObjectRetain(acceleratorPort);
        _acceleratorPort = acceleratorPort;
        _staticBar1 = readIORegU64(acceleratorPort, CFSTR("NVBar1StaticBytes"), 0u) != 0u;
    }
    _bar1WcRingCap = readIORegU64(_acceleratorPort, CFSTR("NVBar1WcRingCap"), 0u);
    _internalBar1Bytes.store(0u, std::memory_order_relaxed);
    _managedBar1Bytes.store(0u, std::memory_order_relaxed);
    _compressionSupported = readIORegBool(_acceleratorPort, CFSTR("NVCompressionSupported"), NO);

    if (!sm ||
        !chipset ||
        !clsGpfifo ||
        !clsEng3D ||
        !clsCompute ||
        !clsCopy ||
        !tpcCount ||
        !vramMb ||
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
    airDesc.disable_tensor_cores = !readIORegBool(acceleratorPort, CFSTR("NVHasTensorCores"), NO);
    if (!nvmtl_device_info_from_desc(&airDesc, chip.c_str(), &_hwInfo))
        return nil;
    _hwInfo.fragment_interlock =
        readIORegU64(acceleratorPort, CFSTR("NVFragmentInterlockCbuf"), 0u) == NV_FRAGMENT_INTERLOCK_CBUF_INDEX;
    if (CFTypeRef topology = copyIORegProperty(acceleratorPort, CFSTR("NVZcullInfo"))) {
        if (CFGetTypeID(topology) == CFDataGetTypeID()) {
            auto data = static_cast<CFDataRef>(topology);
            if (CFDataGetLength(data) == sizeof(_hwInfo.zcull))
                memcpy(&_hwInfo.zcull, CFDataGetBytePtr(data), sizeof(_hwInfo.zcull));
        }
        CFRelease(topology);
    }

    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarSegmentByteThreshold >= 0) {
        // lazyInitialize clears the budget, which would underflow remainingBytes on the first resource.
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
    [self initLimits];
    for (const char *selName : {"initGPUFamilySupport", "initFeatureQueries", "initWorkarounds"}) {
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
            SEL setCpuTypeSel = sel_registerName("setCpuType:");
            if ([tda respondsToSelector:setCpuTypeSel]) {
                reinterpret_cast<void (*)(id, SEL, uint32_t)>(objc_msgSend)(tda, setCpuTypeSel, kGpuCompilerCpuType);
            }
            SEL setSubTypeSel = sel_registerName("setSubType:");
            if ([tda respondsToSelector:setSubTypeSel]) {
                reinterpret_cast<void (*)(id, SEL, uint32_t)>(objc_msgSend)(
                    tda, setSubTypeSel, static_cast<uint32_t>(_hwInfo.sm));
            }
            SEL setVersionSel = sel_registerName("setVersion:");
            if ([tda respondsToSelector:setVersionSel]) {
                struct {
                    uint16_t major;
                    uint8_t minor;
                    uint8_t update;
                } ver {1u, 0u, 0u};
                reinterpret_cast<void (*)(id, SEL, decltype(ver))>(objc_msgSend)(tda, setVersionSel, ver);
            }
            SEL setDriverVersionSel = sel_registerName("setDriverVersion:");
            if ([tda respondsToSelector:setDriverVersionSel]) {
                reinterpret_cast<void (*)(id, SEL, uint64_t)>(objc_msgSend)(tda, setDriverVersionSel, 1ull);
            }
            _targetDeviceArchitecture = tda;
        }
    }

    _airCompiler = nvair_compiler_create_for_device(&airDesc);
    if (!_airCompiler) {
        return nil;
    }
    _cachedQmdBytes = nvair_qmd_size(_airCompiler);
    _compiler = [[NVMTLCompiler alloc] initWithDevice:self];

    _cacheDir = shaderCacheDirectory();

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
    nvmtl_windowserver_configure_backdrop_scale();
    return self;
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
    IOAccelSharedRef sr = [self sharedRef];
    if (!sr) {
        return NO;
    }
    abi->sharedSetupDirtyRing(sr);
    const auto *srRaw = reinterpret_cast<const uint8_t *>(sr);
    const uint64_t readPtrVa = *reinterpret_cast<const uint64_t *>(srRaw + kDirtyRingReadOffset);
    const uint64_t writePtrVa = *reinterpret_cast<const uint64_t *>(srRaw + kDirtyRingWriteOffset);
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
    IOAccelResourceRef resRef = nvmtl_resolve_resource_ref(resource);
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
    IOAccelResourceRef resRef = nvmtl_resolve_resource_ref(resource);
    if (!resRef || !abi->resourceDirtyFaceLevels) {
        return;
    }
    std::lock_guard<std::mutex> lock(_dirtyRingLock);
    (void)abi->resourceDirtyFaceLevels(resRef, face, levelMask);
}

- (void)notifyDirtyVendorCommandForResource:(MTLIOAccelResource *)resource
                                     opcode:(uint32_t)opcode
                                    payload:(uint64_t)payload {
    if (!resource || opcode < kFirstDirtyOpcode || ![self ensureDirtyRingReady]) {
        return;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    IOAccelResourceRef resRef = nvmtl_resolve_resource_ref(resource);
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
}

- (BOOL)ensureDescriptorPoolLocked {
    if (_descPoolReady.load(std::memory_order_acquire)) {
        return YES;
    }

    // The table is read by every shader queue. Charge it to the same bounded aperture as transient uploads.
    NVMTLBuffer *buffer = [[NVMTLBuffer alloc] initBar1VramWithDevice:self
                                                               length:kDescPoolBytes
                                                              options:MTLResourceStorageModePrivate
                                                                bytes:nullptr];
    if (!buffer) {
        buffer = [[NVMTLBuffer alloc] initWithDevice:self
                                              length:kDescPoolBytes
                                             options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined
                                               bytes:nullptr
                                              noCopy:NO
                                         deallocator:nil];
    }
    if (!buffer.contents || !buffer.gpuAddress || buffer.gpuAddress > UINT64_MAX - kDescPoolBytes) {
        return NO;
    }
    // Returning slots during command retirement must not allocate.
    try {
        _freeTicSlots.reserve(kTicPoolCapacity);
        _freeTscSlots.reserve(kTscPoolCapacity);
    } catch (const std::bad_alloc &) {
        return NO;
    }
    _descriptorBuffer = buffer;
    _descriptorCpu = static_cast<uint8_t *>(buffer.contents);
    _descriptorGpu = buffer.gpuAddress;
    if (!buffer.isBar1Vram)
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
- (BOOL)emitChannelInit:(NVMTLPushBuf *)pb computeOnly:(BOOL)computeOnly {
    if (![self ensureDescriptorPool])
        return NO;
    const uint64_t tic = _descriptorGpu + kTicPoolOffset;
    const uint64_t tsc = _descriptorGpu + kTscPoolOffset;
    if (computeOnly)
        return nvmtl_emit_compute_channel_init(&_hwInfo, pb, tic, kTicPoolCapacity, tsc, kTscPoolCapacity, 0, 0);
    return nvmtl_emit_channel_init(&_hwInfo,
                                   pb,
                                   tic,
                                   kTicPoolCapacity,
                                   tsc,
                                   kTscPoolCapacity,
                                   _descriptorGpu + kZeroPageOffset,
                                   _descriptorGpu + kDrawCb0Offset,
                                   0,
                                   0);
}

- (uint64_t)zeroPageGpuVa {
    [self ensureDescriptorPool];
    return _descriptorGpu ? (_descriptorGpu + kZeroPageOffset) : 0u;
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
- (uint64_t)liveChannelResetGeneration {
    if (_statusPage != nullptr) {
        return __atomic_load_n(&_statusPage->channelResetGen, __ATOMIC_ACQUIRE);
    }
    return readIORegU32(_acceleratorPort, CFSTR("NVChannelResetGen"), 0u);
}
- (uint64_t)channelInitGeneration {
    const uint32_t power = _statusPage ? __atomic_load_n(&_statusPage->pmResumeGen, __ATOMIC_ACQUIRE)
                                       : readIORegU32(_acceleratorPort, CFSTR("NVPMResumeGen"), 0u);
    return (self.liveChannelResetGeneration << 32) | power;
}
- (uint64_t)bar1WcRingCap {
    return _bar1WcRingCap;
}
- (BOOL)compressionSupported {
    return _compressionSupported;
}
- (BOOL)reserveBar1Bytes:(uint64_t)bytes managed:(BOOL)managed {
    // Managed buffers cannot spend the credits reserved for descriptors and command rings.
    auto &counter = managed ? _managedBar1Bytes : _internalBar1Bytes;
    const uint64_t internalLimit = std::min<uint64_t>(_bar1WcRingCap / 8u, kTransientPoolMaxBytes);
    const uint64_t limit = managed ? internalLimit / 4u : internalLimit;
    uint64_t used = counter.load(std::memory_order_relaxed);
    while (used <= limit && bytes <= limit - used) {
        if (counter.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

- (void)releaseBar1Bytes:(uint64_t)bytes managed:(BOOL)managed {
    (managed ? _managedBar1Bytes : _internalBar1Bytes).fetch_sub(bytes, std::memory_order_relaxed);
}

- (uint32_t)linearClampTscSlot {
    [self ensureDescriptorPool];
    return _linearClampTscSlot;
}
- (nullable NVMTLBuffer *)descriptorBuffer {
    return [self ensureDescriptorPool] ? _descriptorBuffer : nil;
}

static uint32_t takeTicSlots(std::vector<uint32_t> &available, uint32_t &next, uint32_t count) {
    if (!count || count > kTicPoolCapacity)
        return 0;
    if (available.size() >= count) {
        const auto first = available.end() - count;
        const auto slot = *first;
        uint32_t i = 1;
        while (i < count && first[i] == slot + i)
            ++i;
        if (i == count) {
            available.erase(first, available.end());
            return slot;
        }
    }
    if (next <= kTicPoolCapacity - count) {
        const uint32_t slot = next;
        next += count;
        return slot;
    }
    // Reassemble fragmented runs only when no contiguous space remains at the end.
    while (next < kTicPoolCapacity)
        available.push_back(next++);
    if (available.size() < count)
        return 0;
    std::sort(available.begin(), available.end());
    for (auto first = available.begin(); first <= available.end() - count; ++first) {
        const uint32_t slot = *first;
        if (first[count - 1] == slot + count - 1) {
            available.erase(first, first + count);
            return slot;
        }
    }
    return 0;
}

- (uint32_t)allocTicSlotsWithDescriptors:(const NVMTLTicDesc *)tics count:(uint32_t)count {
    if (!tics)
        return 0;
    std::lock_guard<std::mutex> lock(_poolLock);
    if (![self ensureDescriptorPoolLocked] || !_descriptorCpu)
        return 0;
    const uint32_t slot = takeTicSlots(_freeTicSlots, _nextTicSlot, count);
    if (!slot)
        return 0;
    static_assert(sizeof(*tics) == NVMTL_TIC_SIZE);
    memcpy(_descriptorCpu + kTicPoolOffset + slot * NVMTL_TIC_SIZE, tics, count * sizeof(*tics));
    publishDescriptor(_ticPoolGeneration);
    return slot;
}

- (void)freeTicSlots:(uint32_t)slot count:(uint32_t)count {
    if (!slot || slot >= kTicPoolCapacity || count > kTicPoolCapacity - slot)
        return;
    std::lock_guard<std::mutex> lock(_poolLock);
    for (uint32_t i = 0; i < count; ++i)
        _freeTicSlots.push_back(slot + i);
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
    static constexpr NVMTLCompareFunc compare[] {NVMTL_CMP_NEVER,
                                                 NVMTL_CMP_LESS,
                                                 NVMTL_CMP_LESS_EQUAL,
                                                 NVMTL_CMP_GREATER,
                                                 NVMTL_CMP_GREATER_EQUAL,
                                                 NVMTL_CMP_EQUAL,
                                                 NVMTL_CMP_NOT_EQUAL,
                                                 NVMTL_CMP_ALWAYS};
    constexpr unsigned kCompareShift = 16;
    sd.compare_func = compare[(desc->raw_bits >> kCompareShift) & (std::size(compare) - 1)];
    sd.compare_enable = sd.compare_func != NVMTL_CMP_NEVER;
    sd.max_anisotropy = desc->max_anisotropy ? desc->max_anisotropy : 1u;
    sd.normalized_coords = desc->normalized_coords;
    sd.lod_min_clamp = std::isfinite(desc->lod_min_clamp) ? desc->lod_min_clamp : 0.0f;
    sd.lod_max_clamp = std::isfinite(desc->lod_max_clamp) ? desc->lod_max_clamp : 15.0f;
    sd.border_color = mapAirInlineBorderColor(desc->border_color);

    NVMTLTscDesc tsc {};
    nvmtl_sampler_pack_tsc(&_hwInfo, &sd, &tsc);
    uint32_t slot = [self allocTscSlotLocked:&tsc];
    uint32_t handle = nvmtlSamplerHandle(slot);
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
        return nvmtlSamplerHandle(nvSamp.tscSlot);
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
    uint32_t handle = nvmtlSamplerHandle(slot);
    if (_clampedTscHandles.size() < kClampedTscCacheMax) {
        _clampedTscHandles[key] = handle;
    } else {
        *transientSlot = slot;
    }
    return handle;
}

- (NVMTLFenceOrder &)fenceOrder {
    return _fenceOrder;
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
        try {
            _freeFenceSemSlots.reserve(kFenceSemCapacity);
        } catch (const std::bad_alloc &) {
            return NO;
        }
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
    if (!nvmtl_format_lookup_for_device(&_hwInfo, tex.pixelFormat, &format) ||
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

- (MTLCommandBufferStatus)copyShaderFrom:(NVMTLBuffer *)stage
                                      to:(NVMTLBuffer *)dstSlab
                                  offset:(size_t)dstOff
                                  length:(size_t)totalBytes
                                   error:(NSError **)error {
    NVMTLCommandQueue *queue;
    {
        std::lock_guard<std::mutex> uploadLock(_shaderUploadLock);
        if (!_shaderUploadQueue)
            _shaderUploadQueue = [[NVMTLCommandQueue alloc] initAsyncCopyQueueWithDevice:self
                                                                   maxCommandBufferCount:64u];
        queue = _shaderUploadQueue;
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) {
        *error = shaderCopyError(!queue ? @"Cannot create shader upload queue"
                                 : !cb  ? @"Cannot create shader upload command buffer"
                                        : @"Cannot create shader upload blit encoder",
                                 cb.error);
        return MTLCommandBufferStatusError;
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
    const auto status = cb.status;
    NSError *cause = cb.error;
    if (status != MTLCommandBufferStatusCompleted || cause) {
        *error = shaderCopyError([NSString stringWithFormat:@"Shader upload failed with command buffer status %lu",
                                                            static_cast<unsigned long>(status)],
                                 cause);
        if (status == MTLCommandBufferStatusCompleted)
            return MTLCommandBufferStatusError;
    }
    return status;
}

- (BOOL)fillPrivateBuffer:(NVMTLBuffer *)dstBuffer value:(uint8_t)value header:(nullable id<MTLBuffer>)header {
    const NSUInteger length = dstBuffer.length;
    const NSUInteger start = header.length;
    if (!length || start > length) {
        return NO;
    }
    NVMTLCommandQueue *queue;
    {
        std::lock_guard<std::mutex> uploadLock(_shaderUploadLock);
        if (!_shaderUploadQueue)
            _shaderUploadQueue = [[NVMTLCommandQueue alloc] initAsyncCopyQueueWithDevice:self
                                                                   maxCommandBufferCount:16u];
        queue = _shaderUploadQueue;
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!cb || !blit) {
        return NO;
    }
    auto dst = static_cast<id<MTLBuffer>>(dstBuffer);
    if (header)
        [blit copyFromBuffer:header sourceOffset:0 toBuffer:dst destinationOffset:0 size:start];
    [blit fillBuffer:dst range:NSMakeRange(start, length - start) value:value];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted && !cb.error;
}

- (void)reclaimShaderRangeLocked:(NVMTLShaderRange)range {
    size_t end = range.offset + range.size;
    for (auto it = _freeShaderRanges.begin(); it != _freeShaderRanges.end();) {
        if (it->slab == range.slab && (it->offset == end || it->offset + it->size == range.offset)) {
            range.offset = std::min(range.offset, it->offset);
            end = std::max(end, it->offset + it->size);
            it = _freeShaderRanges.erase(it);
        } else {
            ++it;
        }
    }
    // Only rewind the active tail. Later reservations can already be visible on this slab.
    if (range.slab == _activeShaderSlab && end == _shaderCursor) {
        _shaderCursor = range.offset;
    } else {
        range.size = end - range.offset;
        _freeShaderRanges.push_back(range);
    }
}

- (NVMTLShaderCodeSlice)uploadShaderResult:(const NVAirShaderResult *)result
                                includeSph:(BOOL)includeSph
                                     error:(NSError **)error {
    // A reset on another channel can invalidate a completed copy. Rejoin the current generation once.
    bool retry = false;
    auto slice = [self tryUploadShaderResult:result includeSph:includeSph retryOnReset:&retry error:error];
    if (!retry)
        return slice;
    return [self tryUploadShaderResult:result includeSph:includeSph retryOnReset:nullptr error:error];
}

- (NVMTLShaderCodeSlice)tryUploadShaderResult:(const NVAirShaderResult *)result
                                   includeSph:(BOOL)includeSph
                                 retryOnReset:(bool *)retry
                                        error:(NSError **)error {
    NVMTLShaderCodeSlice slice {};
    if (!result || !result->code || result->code_size == 0u || (result->rodata_size && !result->rodata)) {
        return shaderUploadFailure(error, NVAIR_ERR_INVALID_ARG, @"Invalid shader code or read-only data");
    }

    const size_t sphBytes = includeSph ? sizeof(result->sph) : 0u;
    const bool hasGsSph = includeSph && result->has_gs_sph;
    const size_t gsSphBytes = hasGsSph ? sizeof(result->gs_sph) : 0u;
    const size_t gsSphOff =
        hasGsSph ? alignUp(sphBytes + static_cast<size_t>(result->code_size), NVAIR_SHADER_ALIGNMENT) : 0u;
    const size_t afterCode = hasGsSph ? (gsSphOff + gsSphBytes) : (sphBytes + static_cast<size_t>(result->code_size));
    const bool hasRodata = (result->rodata != nullptr && result->rodata_size > 0u);
    const size_t rodataBytes = hasRodata ? static_cast<size_t>(result->rodata_size) : 0u;
    const size_t rodataOff = hasRodata ? alignUp(afterCode, NVAIR_SHADER_ALIGNMENT) : 0u;
    const size_t totalBytes = hasRodata ? (rodataOff + rodataBytes) : afterCode;

    NVMTLBuffer *targetSlab = nil;
    NVMTLBuffer *stage = nil;
    size_t targetOff = 0u;
    BOOL targetPrivate = NO;
    if (afterCode > UINT32_MAX || totalBytes > UINT32_MAX)
        return shaderUploadFailure(error, NVAIR_ERR_INVALID_ARG, @"Shader upload exceeds the 32-bit size limit");
    const size_t reserved = alignUp(totalBytes, NVAIR_SHADER_ALIGNMENT);
    const size_t hash =
        std::hash<std::string_view> {}({reinterpret_cast<const char *>(result->code), result->code_size});
    std::shared_ptr<NVMTLShaderUpload> upload;
    auto reportFailure = [&] {
        if (upload->copied && retry)
            *retry = true;
        else if (error)
            *error = upload->error ?: shaderCopyError(@"Channel reset during shader upload");
    };
    {
        std::unique_lock<std::mutex> lock(_poolLock);
        const uint64_t generation = self.liveChannelResetGeneration;
        auto matches = [&](const std::shared_ptr<NVMTLShaderUpload> &entry) {
            if (!entry ||
                entry->hash != hash ||
                entry->generation != generation ||
                entry->stage != result->stage ||
                entry->sm != result->sm ||
                entry->sph != bool(includeSph) ||
                entry->gs != hasGsSph ||
                entry->rodataSize != rodataBytes ||
                entry->slice.totalSize != sphBytes + result->code_size ||
                entry->slice.numGprs != result->num_gprs ||
                entry->slice.smemSize != result->smem_size ||
                memcmp(entry->slice.localSize, result->local_size, sizeof(entry->slice.localSize)))
                return false;
            const auto *data = entry->image.data();
            return (!sphBytes || !memcmp(data, result->sph, sphBytes)) &&
                   !memcmp(data + sphBytes, result->code, result->code_size) &&
                   (!hasGsSph || !memcmp(data + gsSphOff, result->gs_sph, gsSphBytes)) &&
                   (!hasRodata || !memcmp(data + rodataOff, result->rodata, rodataBytes));
        };
        for (const auto &entry : _recentUploads) {
            if (matches(entry)) {
#ifdef DEBUG
                if (_captureShaderUploads)
                    ++_uploadHits;
#endif
                return entry->slice;
            }
        }
        auto pending = std::find_if(_pendingUploads.begin(), _pendingUploads.end(), matches);
        if (pending != _pendingUploads.end()) {
            upload = *pending;
#ifdef DEBUG
            if (_captureShaderUploads)
                ++_uploadJoins;
#endif
            upload->completed.wait(lock, [&] { return upload->done; });
            if (upload->slice.valid && upload->generation == self.liveChannelResetGeneration)
                return upload->slice;
            reportFailure();
            return {};
        }
        try {
            // A failed copy must be able to return its range without allocating.
            _freeShaderRanges.reserve(_freeShaderRanges.size() + _pendingUploads.size() + 1);
            upload = std::make_shared<NVMTLShaderUpload>();
            upload->image.resize(totalBytes);
        } catch (const std::bad_alloc &) {
            return shaderUploadFailure(error, NVAIR_ERR_OUT_OF_MEMORY, @"Cannot allocate shader upload image");
        }
        upload->generation = generation;
        upload->hash = hash;
        upload->stage = result->stage;
        upload->sm = result->sm;
        upload->sph = includeSph;
        upload->gs = hasGsSph;
        upload->rodataSize = result->rodata_size;
        upload->slice.totalSize = static_cast<uint32_t>(sphBytes + result->code_size);
        upload->slice.numGprs = result->num_gprs;
        upload->slice.smemSize = result->smem_size;
        memcpy(upload->slice.localSize, result->local_size, sizeof(upload->slice.localSize));
        auto *data = upload->image.data();
        if (includeSph)
            memcpy(data, result->sph, sphBytes);
        memcpy(data + sphBytes, result->code, result->code_size);
        if (hasGsSph)
            memcpy(data + gsSphOff, result->gs_sph, gsSphBytes);
        if (hasRodata)
            memcpy(data + rodataOff, result->rodata, rodataBytes);
        const auto available = std::find_if(_freeShaderRanges.begin(), _freeShaderRanges.end(), [&](const auto &range) {
            return range.size >= reserved;
        });
        const bool reuse = available != _freeShaderRanges.end();
        targetSlab = reuse ? available->slab : _activeShaderSlab;
        targetOff = reuse ? available->offset : _shaderCursor;
        targetPrivate = reuse ? available->isPrivate : _activeShaderIsPrivate;
        const bool grow = !reuse && (!targetSlab || targetOff + reserved > _activeShaderCap);
        if (grow) {
            // Tiered slab growth (1 MiB -> 4 MiB -> 16 MiB) trims per-app idle VRAM across
            // multitasking desktops while keeping full 16 MiB slabs for shader-heavy apps/games.
            const NSUInteger existingSlabs = _shaderSlabs.count;
            const size_t minSlab = (existingSlabs == 0u) ? (1u * 1024u * 1024u)
                                 : (existingSlabs == 1u) ? (4u * 1024u * 1024u)
                                                         : kShaderSlabSize;
            const size_t alignGran = (minSlab < (2u * 1024u * 1024u)) ? (256u * 1024u) : (2u * 1024u * 1024u);
            const size_t slabBytes = alignUp(std::max(reserved, minSlab), alignGran);
            targetOff = 0;
            targetSlab = nil;
            targetPrivate = YES;
            // On ReBAR GPUs, BAR1-mapped VRAM keeps shaders in full-speed local VRAM while
            // letting CPU uploads complete via memcpy+sfence without allocating a CE copy
            // channel or stalling app startup on synchronous waitUntilCompleted round-trips.
            if (_staticBar1 && _bar1WcRingCap >= kRebarWcRingMinBytes) {
                targetSlab = [[NVMTLBuffer alloc] initBar1VramWithDevice:self
                                                                  length:slabBytes
                                                                 options:MTLResourceStorageModePrivate
                                                                   bytes:nullptr];
                if (targetSlab.contents && targetSlab.gpuAddress) {
                    targetPrivate = NO;
                } else {
                    targetSlab = nil;
                }
            }
            if (!targetSlab) {
                targetPrivate = YES;
                targetSlab = [[NVMTLBuffer alloc] initWithDevice:self
                                                          length:slabBytes
                                                         options:MTLResourceStorageModePrivate
                                                           bytes:nullptr
                                                          noCopy:NO
                                                     deallocator:nil];
            }
            if (!targetSlab.gpuAddress) {
                targetPrivate = NO;
                targetSlab = [[NVMTLBuffer alloc] initWithDevice:self
                                                          length:slabBytes
                                                         options:MTLResourceStorageModeShared
                                                           bytes:nullptr
                                                          noCopy:NO
                                                     deallocator:nil];
                if (!targetSlab.contents || !targetSlab.gpuAddress)
                    return shaderUploadFailure(error, NVAIR_ERR_OUT_OF_MEMORY, @"Cannot allocate shader code slab");
            }
        }
        if (targetPrivate) {
            stage = [self acquireTransientSlabMinBytes:totalBytes];
            if (!stage.contents || !stage.gpuAddress || stage.length < totalBytes)
                return shaderUploadFailure(error, NVAIR_ERR_OUT_OF_MEMORY, @"Cannot allocate shader staging buffer");
        }
        if (!appendCommandRecord(_pendingUploads, upload)) {
            [self recycleTransientSlab:stage];
            return shaderUploadFailure(error, NVAIR_ERR_OUT_OF_MEMORY, @"Cannot record pending shader upload");
        }
        if (reuse) {
            available->offset += reserved;
            available->size -= reserved;
            if (!available->size)
                _freeShaderRanges.erase(available);
        } else {
            if (grow) {
                [_shaderSlabs addObject:targetSlab];
                _activeShaderSlab = targetSlab;
                _activeShaderIsPrivate = targetPrivate;
                _activeShaderCap = targetSlab.length;
            }
            _shaderCursor = targetOff + reserved;
        }
    }

    auto *dst =
        static_cast<uint8_t *>(targetPrivate ? stage.contents : targetSlab.contents) + (targetPrivate ? 0 : targetOff);
    memcpy(dst, upload->image.data(), totalBytes);
#if defined(__x86_64__)
    __builtin_ia32_sfence();
#endif
    std::atomic_thread_fence(std::memory_order_release);

    NSError *failure = nil;
    const auto status = targetPrivate ? [self copyShaderFrom:stage
                                                          to:targetSlab
                                                      offset:targetOff
                                                      length:totalBytes
                                                       error:&failure]
                                      : MTLCommandBufferStatusCompleted;
    const bool retired = status == MTLCommandBufferStatusCompleted || status == MTLCommandBufferStatusError;
    if (stage && retired)
        [self recycleTransientSlab:stage];

    {
        std::lock_guard<std::mutex> lock(_poolLock);
        _pendingUploads.erase(std::find(_pendingUploads.begin(), _pendingUploads.end(), upload));
        upload->copied = status == MTLCommandBufferStatusCompleted;
        if (upload->copied && upload->generation == self.liveChannelResetGeneration) {
            const uint64_t targetGpuVa = targetSlab.gpuAddress + targetOff;
            // Published slices stay immutable. Consumers must see the new generation before the program VA.
            _shaderSlabGeneration.fetch_add(1u, std::memory_order_release);
            slice = upload->slice;
            slice.backingBuffer = targetSlab;
            slice.gpuVa = targetGpuVa;
            slice.gsHdrGpuVa = hasGsSph ? targetGpuVa + gsSphOff : 0u;
            slice.rodataGpuVa = hasRodata ? targetGpuVa + rodataOff : 0u;
            slice.valid = true;
            _recentUploads[_nextUpload] = upload;
            _nextUpload = (_nextUpload + 1u) % std::size(_recentUploads);
        } else {
            upload->error = failure;
            reportFailure();
            if (retired)
                [self reclaimShaderRangeLocked:NVMTLShaderRange {targetSlab, targetOff, reserved, targetPrivate}];
#ifdef DEBUG
            if (_captureShaderUploads)
                ++_uploadFailures;
#endif
        }
        upload->slice = slice;
        upload->done = true;
    }
    upload->completed.notify_all();
    return slice;
}

- (NVMTLShaderCodeSlice)builtinShaderSlice:(NVAirBuiltinShader)kind {
    return [self builtinShaderSlice:kind error:nil];
}

- (NVMTLShaderCodeSlice)builtinShaderSlice:(NVAirBuiltinShader)kind error:(NSError **)error {
    const uint32_t idx = static_cast<uint32_t>(kind);
    if (idx >= NVAIR_BUILTIN_COUNT)
        return shaderUploadFailure(error, NVAIR_ERR_INVALID_ARG, @"Invalid builtin shader");
    if (!_airCompiler)
        return shaderUploadFailure(error, NVAIR_ERR_NAK_COMPILE, @"Builtin shader compiler unavailable");

    std::lock_guard<std::mutex> lock(_builtinLock);
    if (_builtinSlices[idx].valid) {
        return _builtinSlices[idx];
    }

    NVAirShaderResult *res = nullptr;
    const auto status = nvair_compile_builtin_shader(_airCompiler, kind, &res);
    if (status != NVAIR_OK || !res) {
        if (res)
            nvair_result_destroy(res);
        return shaderUploadFailure(error,
                                   status == NVAIR_OK ? NVAIR_ERR_NAK_COMPILE : status,
                                   [NSString stringWithFormat:@"Cannot compile builtin shader %u", idx]);
    }

    BOOL isComputeBuiltin = (kind == NVAIR_BUILTIN_INDIRECT_DISPATCH_PREP_CS ||
                             kind == NVAIR_BUILTIN_ICB_COMPUTE_PREP_CS ||
                             kind == NVAIR_BUILTIN_ICB_RENDER_PREP_CS ||
                             kind == NVAIR_BUILTIN_BUFFER_COPY_CS ||
                             kind == NVAIR_BUILTIN_BUFFER_FILL_CS);
    NVMTLShaderCodeSlice slice = [self uploadShaderResult:res includeSph:!isComputeBuiltin error:error];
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

- (NVMTLGpuSlabAlloc)allocIcbTemplateForRender:(BOOL)render
                                       backing:(NVMTLBuffer *__strong _Nullable *_Nullable)backing {
    static_assert(NV_ICB_TEMPLATE_SLAB_BYTES % kVramSlabAlignment == 0);
    static_assert(NV_ICB_TEMPLATE_SLAB_BYTES % NV_ICB_RENDER_TMPL_BYTES == 0);
    static_assert(sizeof(NVAirIcbComputeTemplate) <= NV_ICB_TEMPLATE_SLAB_BYTES);
    const size_t stride =
        render ? NV_ICB_RENDER_TMPL_BYTES : alignUp(sizeof(NVAirIcbComputeTemplate), kNVMTLSlabAlignment);
    std::lock_guard<std::mutex> lock(_poolLock);
    auto &slabs = render ? _renderTemplateSlabs : _computeTemplateSlabs;
    auto &cursor = render ? _renderTemplateCursor : _computeTemplateCursor;
    NVMTLBuffer *slab = slabs.lastObject;
    if (!slab || cursor > NV_ICB_TEMPLATE_SLAB_BYTES - stride) {
        slab = nil;
        if (_staticBar1) {
            slab = [[NVMTLBuffer alloc] initBar1VramWithDevice:self
                                                        length:NV_ICB_TEMPLATE_SLAB_BYTES
                                                       options:MTLResourceStorageModePrivate
                                                         bytes:nullptr];
        }
        if (!slab) {
            slab = [[NVMTLBuffer alloc]
                initWithDevice:self
                        length:NV_ICB_TEMPLATE_SLAB_BYTES
                       options:(MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined)
                         bytes:nullptr
                        noCopy:NO
                   deallocator:nil];
        }
        if (!slab.contents || !slab.gpuAddress || slab.length != NV_ICB_TEMPLATE_SLAB_BYTES)
            return {};
        // Every render slot is addressable by submitted ICBs. Only an explicit pipeline publishes it.
        if (render) {
            auto *slots = static_cast<NVAirIcbRenderTemplate *>(slab.contents);
            for (size_t i = 0; i < slab.length / stride; ++i)
                slots[i].publication = 0;
            __builtin_ia32_sfence();
        }
        if (!slabs)
            slabs = [[NSMutableArray alloc] init];
        [slabs addObject:slab];
        cursor = 0;
    }
    const auto offset = cursor;
    cursor += stride;
    if (backing)
        *backing = slab;
    return {slab.gpuAddress + offset, static_cast<uint8_t *>(slab.contents) + offset, stride, true};
}

- (uint64_t)publishComputeTemplate:(const NVAirIcbComputeTemplate *)data
                            shader:(const NVAirShaderResult *)shader
                           backing:(NVMTLBuffer *__strong _Nullable *_Nonnull)backing {
    NVMTLGpuSlabAlloc slot = [self allocIcbTemplateForRender:NO backing:backing];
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
        templates = [_computeTemplateSlabs copy];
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

- (NVMTLBuffer *)publishRenderTemplate:(NVMTLRenderTemplateRecord)record
                      explicitPipeline:(nullable NVMTLRenderPipelineState *)pipeline {
    std::lock_guard<std::mutex> lock(_poolLock);
    for (NVMTLBuffer *buffer in _renderTemplateSlabs) {
        const auto offset = record.gpuVa - buffer.gpuAddress;
        if (offset >= NV_ICB_TEMPLATE_SLAB_BYTES || offset % NV_ICB_RENDER_TMPL_BYTES)
            continue;
        // Inherited pipelines bind their own backing and scratch outside the switching table.
        if (!pipeline)
            return buffer;
        // Shader slabs are append-only. Reused shader code can belong to an older slab.
        NSUInteger shaderCount = 0;
        for (NVMTLBuffer *shader : {pipeline.vertexShaderBuffer,
                                    pipeline.fragmentShaderBuffer,
                                    pipeline.patchVertexBuffer,
                                    pipeline.patchControlBuffer}) {
            if (!shader)
                continue;
            const auto index = [_shaderSlabs indexOfObjectIdenticalTo:shader];
            if (!_shaderSlabs || index >= UINT32_MAX)
                return nil;
            shaderCount = std::max(shaderCount, index + 1);
        }
        uint64_t perWarp = 0, perTpc = 0, total = 0;
        if (!nvmtl_compute_slm_layout(
                self.hwInfo, record.slmBytesPerLane, record.crsBytesPerWarp, &perWarp, &perTpc, &total))
            return nil;
        auto *slot = reinterpret_cast<NVAirIcbRenderTemplate *>(static_cast<uint8_t *>(buffer.contents) + offset);
        // The payload was drained before publication. The GPU can observe only a complete pair of requirements.
        __atomic_store_n(&slot->publication, (perWarp << 32) | shaderCount, __ATOMIC_RELEASE);
        __builtin_ia32_sfence();
        _renderSlmBytesPerLane = std::max(_renderSlmBytesPerLane, record.slmBytesPerLane);
        _renderCrsBytesPerWarp = std::max(_renderCrsBytesPerWarp, record.crsBytesPerWarp);
        return buffer;
    }
    return nil;
}

- (NVMTLRenderTemplateFrontier)renderTemplateFrontier {
    std::lock_guard<std::mutex> lock(_poolLock);
    return {_renderSlmBytesPerLane, _renderCrsBytesPerWarp, [_renderTemplateSlabs copy], [_shaderSlabs copy]};
}

- (nullable NVMTLBuffer *)takeTransientSlab:(size_t)wantBytes allowShared:(BOOL)allowShared NS_RETURNS_RETAINED {
    std::lock_guard<std::mutex> lock(_transientPoolLock);
    NSUInteger bestIdx = NSNotFound;
    NSUInteger bestCap = NSUIntegerMax;
    bool bestLocal = false;
    for (NSUInteger i = _freeTransientSlabs.count; i > 0u; --i) {
        NVMTLBuffer *candidate = _freeTransientSlabs[i - 1u];
        const NSUInteger cap = candidate.length;
        const bool local = candidate.isBar1Vram;
        if (cap < wantBytes || (!local && !allowShared))
            continue;
        // Borrow the largest normal growth tier only when a fresh BAR1 allocation failed.
        if (cap - wantBytes > wantBytes && !(local && allowShared && cap <= kTransientSlabBytes))
            continue;
        if (local != bestLocal ? local : cap < bestCap) {
            bestIdx = i - 1u;
            bestCap = cap;
            bestLocal = local;
            if (local && cap == wantBytes)
                break;
        }
    }
    if (bestIdx == NSNotFound)
        return nil;
    NVMTLBuffer *candidate = _freeTransientSlabs[bestIdx];
    [_freeTransientSlabs removeObjectAtIndex:bestIdx];
    auto &used = bestLocal ? _freeBar1TransientBytes : _freeTransientBytes;
    used -= bestCap;
    return candidate;
}

- (nullable NVMTLBuffer *)acquireTransientSlabMinBytes:(size_t)minBytes NS_RETURNS_RETAINED {
    if (minBytes > SIZE_MAX - (kNVMTLPageBytes - 1u)) {
        return nil;
    }
    const size_t defaultSlabBytes = _staticBar1 ? kTransientSlabBytes : kTransientBar1SlabBytes;
    const size_t wantBytes = alignUp(std::max(minBytes, defaultSlabBytes), kNVMTLPageBytes);
    if (_bar1WcRingCap > 0u && wantBytes <= kTransientBar1MaxSlabBytes) {
        if (NVMTLBuffer *cached = [self takeTransientSlab:wantBytes allowShared:NO])
            return cached;
        // The free pool counts slab lengths, so expose the full BIG-page charge on local slabs.
        NVMTLBuffer *bar1Slab = [[NVMTLBuffer alloc] initBar1VramWithDevice:self
                                                                     length:alignUp(wantBytes, kVramSlabAlignment)
                                                                    options:MTLResourceStorageModePrivate
                                                                      bytes:nullptr];
        if (bar1Slab) {
            return bar1Slab;
        }
    }
    if (NVMTLBuffer *cached = [self takeTransientSlab:wantBytes allowShared:YES])
        return cached;
    NVMTLBuffer *slab =
        [[NVMTLBuffer alloc] initWithDevice:self
                                     length:wantBytes
                                    options:(MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined)
                                      bytes:nullptr
                                     noCopy:NO
                                deallocator:nil];
    return [slab contents] && [slab gpuAddress] ? slab : nil;
}

- (void)scheduleIdleBar1TrimLocked {
    if (_staticBar1 ||
        _freeBar1TransientBytes <= kIdleBar1Bytes ||
        _inFlightCommandBuffers.load(std::memory_order_acquire))
        return;
    _bar1TrimDeadline = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + NSEC_PER_SEC;
    if (!_bar1TrimScheduled)
        [self scheduleBar1TrimAfter:NSEC_PER_SEC];
}

- (void)scheduleBar1TrimAfter:(int64_t)delay {
    _bar1TrimScheduled = true;
    __weak NVMTLDevice *weakSelf = self;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, delay), dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        [weakSelf trimIdleBar1Slabs];
    });
}

- (void)trimIdleBar1Slabs {
    NSMutableArray<NVMTLBuffer *> *evicted = nil;
    {
        std::lock_guard<std::mutex> lock(_transientPoolLock);
        _bar1TrimScheduled = false;
        if (_staticBar1 ||
            _freeBar1TransientBytes <= kIdleBar1Bytes ||
            _inFlightCommandBuffers.load(std::memory_order_acquire) != 0u) {
            return;
        }
        const uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (now < _bar1TrimDeadline) {
            [self scheduleBar1TrimAfter:static_cast<int64_t>(_bar1TrimDeadline - now)];
            return;
        }
        size_t kept = 0u;
        for (NSUInteger i = _freeTransientSlabs.count; i > 0u; --i) {
            NVMTLBuffer *slab = _freeTransientSlabs[i - 1u];
            if (slab.isBar1Vram) {
                if (slab.length <= kIdleBar1Bytes - kept) {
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
    [evicted removeAllObjects];
    evicted = nil;
}

- (void)recycleTransientSlabLocked:(NVMTLBuffer *)slab {
    const NSUInteger bytes = slab.length;
    if (!bytes || bytes > kTransientBar1MaxSlabBytes) {
        return;
    }
    const bool local = slab.isBar1Vram;
    const size_t activeBar1Limit =
        std::max(kIdleBar1Bytes, std::min<size_t>(static_cast<size_t>(_bar1WcRingCap / 16u), kActiveBar1PoolBytes));
    const size_t limit = (local && !_staticBar1) ? activeBar1Limit : kTransientPoolMaxBytes;
    size_t &used = local ? _freeBar1TransientBytes : _freeTransientBytes;
    if (used <= limit && bytes <= limit - used) {
        [_freeTransientSlabs addObject:slab];
        used += bytes;
    }
}

- (void)recycleTransientSlab:(nullable NVMTLBuffer *)slab {
    if (slab) {
        std::lock_guard<std::mutex> lock(_transientPoolLock);
        [self recycleTransientSlabLocked:slab];
        [self scheduleIdleBar1TrimLocked];
    }
}

- (void)recycleTransientSlabs:(NSArray<NVMTLBuffer *> *)slabs {
    if (slabs.count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_transientPoolLock);
    for (NVMTLBuffer *slab in slabs) {
        [self recycleTransientSlabLocked:slab];
    }
    [self scheduleIdleBar1TrimLocked];
}

- (void)commandBufferDidCommit {
    _inFlightCommandBuffers.fetch_add(1u, std::memory_order_acq_rel);
}

- (void)commandBufferDidComplete {
    const uint32_t prev = _inFlightCommandBuffers.fetch_sub(1u, std::memory_order_acq_rel);
    if (prev != 1u || _staticBar1) {
        return;
    }
    std::lock_guard<std::mutex> lock(_transientPoolLock);
    [self scheduleIdleBar1TrimLocked];
}

- (nullable id)compiler {
    return _compiler;
}

- (NVMTLIndirectArgumentBufferCapabilities)indirectArgumentBufferCapabilities {
    return NVMTLIndirectArgumentBufferCapabilities {.tier = 1u};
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
- (BOOL)supportsMeshShadersInICB {
    return NO;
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
    return YES;
}
- (BOOL)supportsIndirectTessellation {
    return YES;
}
- (BOOL)requiresRaytracingEmulation {
    return YES;
}
- (BOOL)supportsRaytracingFromRender {
    return self.supportsRaytracing && self.supportsFunctionPointersFromRender;
}
- (NSData *)raytracingRuntime {
    static NSData *runtime;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSBundle *metal = [NSBundle bundleForClass:[MTLComputePipelineDescriptor class]];
        NSURL *url = [metal URLForResource:@"MTLRaytracingRuntime" withExtension:@"rtlib"];
        if (!url || ![metal URLForResource:@"MTLBVHBuilder" withExtension:@"metallib"])
            return;
        NSData *data = [NSData dataWithContentsOfURL:url options:NSDataReadingMappedIfSafe error:nil];
        if (nvair_supports_raytracing_runtime(data.bytes, data.length))
            runtime = data;
    });
    return runtime;
}
- (BOOL)supportsRaytracing {
    return [super supportsRaytracing] && self.raytracingRuntime != nil;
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
- (BOOL)supportsSparseTextures {
    return NO;
}
- (BOOL)supportsSparseDepthAttachments {
    return NO;
}
- (BOOL)supportsSparseHeaps {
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
    if (@available(macOS 14.0, *))
        return YES;
    return NO;
}
- (BOOL)supportsMSAAStencilResolve {
    return YES;
}
- (BOOL)supportsMSAAStencilResolveFilter {
    return YES;
}
- (BOOL)supportsStencilFeedback {
    return NO;
}
- (BOOL)supportsProgrammableBlending {
    return NO;
}
- (BOOL)supportsRasterOrderGroups {
    return _hwInfo.fragment_interlock;
}
- (BOOL)supportsBinaryArchives {
    return YES;
}
- (BOOL)supportsPipelineLibraries {
    // Named lookup currently supports compute pipelines only.
    return NO;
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
- (BOOL)supportsAtomicFloat {
    return YES;
}
- (BOOL)supportsAtomicUlongVoidMinMax {
    return YES;
}
- (BOOL)isLowPower {
    return NO;
}
- (BOOL)isRemovable {
    return _policyPreferRemovable ? YES : [super isRemovable];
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
    return _hwInfo.fragment_interlock;
}
- (BOOL)supports32BitFloatFiltering {
    return YES;
}
- (BOOL)supports32bpcMSAATextures {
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
- (BOOL)supportsCustomBorderColor {
    return YES;
}
- (BOOL)supportsSamplerAddressModeClampToHalfBorder {
    return YES;
}
- (BOOL)supportsQueryTextureLOD {
    return YES;
}
- (BOOL)supportsNonZeroTextureWriteLOD {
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
    [super initLimits];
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
    return MTLSizeMake(NVAIR_MAX_WORKGROUP_THREADS, NVAIR_MAX_WORKGROUP_THREADS, NVAIR_MAX_WORKGROUP_DEPTH);
}
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format {
    (void)format;
    return kLinearTextureAlignment;
}
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format {
    (void)format;
    return 16u;
}
- (NSUInteger)linearTextureAlignmentBytes {
    return kLinearTextureAlignment;
}
- (NSUInteger)deviceLinearTextureAlignmentBytes {
    return kLinearTextureAlignment;
}
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes {
    return kLinearTextureAlignment;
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
    NVMTLRenderPassDesc rp {};
    rp.sample_count = static_cast<uint32_t>(count);
    uint32_t words[4];
    nvmtl_pack_sample_positions(&rp, words);
    for (NSUInteger i = 0; i < count; ++i) {
        const uint8_t xy = reinterpret_cast<const uint8_t *>(words)[i % NV_ROOT_CBUF_SAMPLE_LOCS_COUNT];
        positions[i] = MTLSamplePositionMake(float(xy & (NVMTL_SAMPLE_GRID - 1)) / float(NVMTL_SAMPLE_GRID),
                                             float(xy >> NVMTL_SAMPLE_COORD_BITS) / float(NVMTL_SAMPLE_GRID));
    }
}

- (NSUInteger)halfFPConfig {
    return kSupportedFPConfig;
}
- (NSUInteger)singleFPConfig {
    return kSupportedFPConfig;
}
- (NSUInteger)doubleFPConfig {
    return kSupportedFPConfig;
}

- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    // Preserve exact byte length and 32-byte hardware alignment (matching LDG/STG and NIL pitch/base)
    // so MTLHeap sub-allocations do not inflate past maxAvailableSizeWithAlignment:.
    MTLSizeAndAlign res {length, 32u};
    return res;
}

- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor *)desc {
    MTLSizeAndAlign res {kNVMTLPageBytes, kNVMTLSlabAlignment};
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
        NSUInteger align = layout.align_bytes ? static_cast<NSUInteger>(layout.align_bytes) : kLinearTextureAlignment;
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

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wdeprecated-implementations"
- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily {
    switch (static_cast<NSInteger>(gpuFamily)) {
    case MTLGPUFamilyCommon1:
    case MTLGPUFamilyCommon2:
    case MTLGPUFamilyCommon3:
    case MTLGPUFamilyMac1:
    case MTLGPUFamilyMac2:
    case MTLGPUFamilyMetal3:
        return YES;
    default:
        return NO;
    }
}

- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet {
    switch (static_cast<NSUInteger>(featureSet)) {
    case MTLFeatureSet_macOS_GPUFamily1_v1:
    case MTLFeatureSet_macOS_GPUFamily1_v2:
    case MTLFeatureSet_macOS_ReadWriteTextureTier2:
    case MTLFeatureSet_macOS_GPUFamily1_v3:
    case MTLFeatureSet_macOS_GPUFamily1_v4:
    case MTLFeatureSet_macOS_GPUFamily2_v1:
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
    const MTLResourceOptions placement = options & (MTLResourceStorageModeMask | MTLResourceCPUCacheModeMask);
    if (placement == (MTLResourceStorageModeManaged | MTLResourceCPUCacheModeWriteCombined) &&
        length <= NV_HW_CBUF_MAX_BYTES) {
        NVMTLBuffer *buffer = [[NVMTLBuffer alloc] initBar1VramWithDevice:self
                                                                   length:length
                                                                  options:options
                                                                    bytes:pointer];
        if (buffer)
            return static_cast<id<MTLBuffer>>(buffer);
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
    IOSurfaceRef surface = [descriptor respondsToSelector:@selector(iosurface)] ? descriptor.iosurface : nullptr;
    if (surface) {
        return [self newBufferWithIOSurface:surface];
    }
    const BOOL noCopy = [descriptor respondsToSelector:@selector(noCopy)] ? descriptor.noCopy : NO;
    void (^deallocator)(void *, NSUInteger) = nil;
    if ([descriptor respondsToSelector:@selector(deallocator)]) {
        deallocator = descriptor.deallocator;
    }
    void *contents = [descriptor respondsToSelector:@selector(contents)] ? descriptor.contents : nullptr;
    if (!noCopy && !deallocator) {
        return [self newOwnedBufferWithLength:descriptor.length options:descriptor.resourceOptions bytes:contents];
    }
    return static_cast<id<MTLBuffer>>([[NVMTLBuffer alloc] initWithDevice:self
                                                                   length:descriptor.length
                                                                  options:descriptor.resourceOptions
                                                                    bytes:contents
                                                                   noCopy:noCopy
                                                              deallocator:deallocator]);
}

- (nullable id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)iosurface {
    return static_cast<id<MTLBuffer>>([[NVMTLBuffer alloc] initWithDevice:self iosurface:iosurface]);
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    return static_cast<id<MTLTexture>>([NVMTLTexture newTextureWithDevice:self descriptor:descriptor]);
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          iosurface:(IOSurfaceRef)iosurface
                                              plane:(NSUInteger)plane {
    return static_cast<id<MTLTexture>>([NVMTLTexture newTextureWithDevice:self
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
    return static_cast<id<MTLVisibleFunctionTable>>([[NVMTLVisibleFunctionTable alloc]
        initWithDevice:self
         functionCount:descriptor.functionCount
          functionType:MTLFunctionTypeVisible
              pipeline:nil
                 stage:NVAIR_STAGE_UNKNOWN]);
}

NSData *extractLibraryContainerData(id<MTLLibrary> library) {
    if (!library) {
        return nil;
    }
    if ([library isKindOfClass:[NVMTLLibrary class]]) {
        return static_cast<NVMTLLibrary *>(library).metallibData;
    }
    SEL ldcSel = sel_registerName("libraryDataContents");
    if ([library respondsToSelector:ldcSel]) {
        id obj = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(library, ldcSel);
        return extractNSDataFromBitcodeObj(obj);
    }
    return nil;
}

- (nullable id<MTLDynamicLibrary>)_newDynamicLibraryWithDescriptor:(id<NVMTLDynamicLibraryDescriptorSPI>)descriptor
                                                 computeDescriptor:(nullable MTLComputePipelineDescriptor *)compute
                                                             error:(NSError *_Nullable *_Nullable)error {
    if ([descriptor respondsToSelector:@selector(url)] && descriptor.url)
        return [self newDynamicLibraryWithURL:descriptor.url error:error];
    id<MTLLibrary> library = [descriptor respondsToSelector:@selector(library)] ? descriptor.library : nil;
    return [self newDynamicLibrary:library computeDescriptor:compute error:error];
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError *_Nullable *_Nullable)error {
    if (!library || library.device != static_cast<id<MTLDevice>>(self)) {
        if (error) {
            *error = [NSError errorWithDomain:MTLDynamicLibraryDomain
                                         code:MTLDynamicLibraryErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Expected a library from this device"}];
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

    const auto generation = self.channelInitGeneration;
    const uint64_t queryNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (generation & 1U) {
        if (cpuTimestamp)
            *cpuTimestamp = queryNs;
        if (gpuTimestamp)
            *gpuTimestamp = 0;
        return;
    }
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
        if (!_tsCalibrated ||
            _tsGeneration != generation ||
            clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - _tsCpuBaseNs >= maxAgeNs) {
            _tsCalibrated = NO;
            _tsGeneration = generation;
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
                    if (self.channelInitGeneration != generation)
                        break;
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
        if (calibrated && self.channelInitGeneration == generation) {
            int64_t delta = static_cast<int64_t>(nowCpu) - static_cast<int64_t>(cpuBase);
            *gpuTimestamp = static_cast<uint64_t>(static_cast<int64_t>(gpuBase) + delta);
        } else {
            *gpuTimestamp = 0;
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
        static const char kGlLibDir[] = "/System/Library/Frameworks/OpenGL.framework/Versions/A/Libraries";
        static const char kGpuCompilerVersDir[] = "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions";
        const std::vector<std::string> candidates =
            nvmtl_collect_glvm_plugin_candidates(kGlLibDir, kGpuCompilerVersDir);
        for (const std::string &glvmPath : candidates) {
            void *hGlvm = dlopen(glvmPath.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (!hGlvm) {
                continue;
            }
            // Resolve LLVM symbols through hGlvm so dyld binds the plugin's own linked libLLVM ABI.
            NVMTLGLVMBridge b {};
            b.contextCreate = reinterpret_cast<NVMTLGLVMBridge::ContextCreateFn>(dlsym(hGlvm, "LLVMContextCreate"));
            b.contextDispose = reinterpret_cast<NVMTLGLVMBridge::ContextDisposeFn>(dlsym(hGlvm, "LLVMContextDispose"));
            b.disposeModule = reinterpret_cast<NVMTLGLVMBridge::DisposeModuleFn>(dlsym(hGlvm, "LLVMDisposeModule"));
            b.writeBitcode =
                reinterpret_cast<NVMTLGLVMBridge::WriteBitcodeFn>(dlsym(hGlvm, "LLVMWriteBitcodeToMemoryBuffer"));
            b.getBufStart = reinterpret_cast<NVMTLGLVMBridge::GetBufStartFn>(dlsym(hGlvm, "LLVMGetBufferStart"));
            b.getBufSize = reinterpret_cast<NVMTLGLVMBridge::GetBufSizeFn>(dlsym(hGlvm, "LLVMGetBufferSize"));
            b.disposeBuf = reinterpret_cast<NVMTLGLVMBridge::DisposeBufFn>(dlsym(hGlvm, "LLVMDisposeMemoryBuffer"));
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
    NVMTLRenderPipelineState *pso = [[NVMTLRenderPipelineState alloc] initWithDevice:self
                                                                      meshDescriptor:descriptor
                                                                             options:options
                                                                               error:error];
    if (reflection) {
        *reflection = pso.synthesizedReflection;
    }
    return static_cast<id<MTLRenderPipelineState>>(pso);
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
