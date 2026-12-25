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
#include <map>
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
static constexpr size_t kTransientSlabBytes = 0x00040000u;
static constexpr size_t kIdleTransientBytes = 2u * kTransientSlabBytes;
static constexpr size_t kActiveTransientBytes = 8u * 1024u * 1024u;
static constexpr size_t kTransientMaxSlabBytes = 0x00400000u;
static constexpr size_t kInternalBar1MaxBytes = 0x04000000u;
static constexpr size_t kPersistentSlabAlignment = 64u * 1024u;
static constexpr size_t kPersistentSlabBytes = 256u * 1024u;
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
    attachProtocolByName("NVMTLTensor", "MTLTensorSPI");
    attachProtocolByName("NVMTL4CommandQueue", "MTL4CommandQueueSPI");
    attachProtocolByName("NVMTL4CommandBuffer", "MTL4CommandBufferSPI");
    attachProtocolByName("NVMTL4ComputeCommandEncoder", "MTL4ComputeCommandEncoderSPI");
    attachProtocolByName("NVMTL4RenderCommandEncoder", "MTL4RenderCommandEncoderSPI");
    attachProtocolByName("NVMTL4ArgumentTable", "MTL4ArgumentTableSPI");
    attachProtocolByName("NVMTL4CommandAllocator", "MTL4CommandAllocatorSPI");
    attachProtocolByName("NVMTL4Compiler", "MTL4CompilerSPI");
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
    std::condition_variable completed;
    bool done = false;
};

struct NVMTLWeakObject {
    __weak id object;
};

struct NVMTLAddressRange {
    uint64_t length;
    const void *owner;
    __weak NVMTLBuffer *buffer;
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
    NVMTLBuffer *_statusPageBuffer;
    const NVSharedStatusPage *_statusPage;

    NVMTLBuffer *_descriptorBuffer;
    uint8_t *_descriptorCpu;
    uint64_t _descriptorGpu;

    std::mutex _poolLock;
    std::vector<NVMTLRenderTemplateRecord> _renderTemplates;
    uint32_t _icbSlmBytesPerLane;
    uint32_t _icbCrsBytesPerWarp;
    std::mutex _addressLock;
    std::multimap<uint64_t, NVMTLAddressRange> _addressRanges;
    uint64_t _longestAddressRange;
    std::unordered_map<uint32_t, NVMTLWeakObject> _descriptorObjects;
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
    uint64_t _transientTrimDeadline;
    bool _transientTrimScheduled;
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
    NVMTLBuffer *buffer = [[NVMTLBuffer alloc] initBar1VramWithDevice:self length:kDescPoolBytes];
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
    const uint64_t limit = std::min<uint64_t>(_bar1WcRingCap / 8u, kInternalBar1MaxBytes);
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

static uint32_t takeTicSlots(std::vector<uint32_t> &available, uint32_t &next, bool cube) {
    if (!cube && !available.empty()) {
        auto slot = available.back();
        available.pop_back();
        return slot;
    }
    const uint32_t count = cube ? NV_TEXTURE_CUBE_FACE_TIC_OFFSET + 1 : 1;
    if (cube &&
        available.size() >= count &&
        available.back() == available[available.size() - count] + NV_TEXTURE_CUBE_FACE_TIC_OFFSET) {
        const uint32_t slot = available[available.size() - count];
        available.resize(available.size() - count);
        return slot;
    }
    if (next <= kTicPoolCapacity - count) {
        const uint32_t slot = next;
        next += count;
        return slot;
    }
    if (!cube)
        return 0;
    // A cube needs consecutive slots even when single descriptors have fragmented the pool.
    if (next < kTicPoolCapacity)
        available.push_back(next++);
    std::sort(available.begin(), available.end());
    auto pair = std::adjacent_find(available.begin(), available.end(), [](uint32_t a, uint32_t b) {
        return b == a + NV_TEXTURE_CUBE_FACE_TIC_OFFSET;
    });
    if (pair == available.end())
        return 0;
    const auto slot = *pair;
    available.erase(pair, pair + count);
    return slot;
}

- (uint32_t)allocTicSlotWithDescriptor:(const NVMTLTicDesc *)tic cubeFaces:(const NVMTLTicDesc *_Nullable)faces {
    if (!tic) {
        return 0u;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    if (![self ensureDescriptorPoolLocked] || !_descriptorCpu) {
        return 0u;
    }
    const uint32_t slot = takeTicSlots(_freeTicSlots, _nextTicSlot, faces != nullptr);
    if (!slot)
        return 0;
    const uint32_t off = static_cast<uint32_t>(kTicPoolOffset) + slot * NVMTL_TIC_SIZE;
    memcpy(_descriptorCpu + off, tic, sizeof(*tic));
    if (faces)
        memcpy(_descriptorCpu + off + NV_TEXTURE_CUBE_FACE_TIC_OFFSET * NVMTL_TIC_SIZE, faces, sizeof(*faces));
    publishDescriptor(_ticPoolGeneration);
    return slot;
}

- (uint32_t)allocTicSlots:(uint32_t)count {
    if (count == 0u || count >= kTicPoolCapacity) {
        return 0u;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    if (![self ensureDescriptorPoolLocked] || !_descriptorCpu) {
        return 0u;
    }
    if (_nextTicSlot <= kTicPoolCapacity - count) {
        const uint32_t slot = _nextTicSlot;
        _nextTicSlot += count;
        return slot;
    }
    std::sort(_freeTicSlots.begin(), _freeTicSlots.end());
    for (size_t i = 0u; i + count <= _freeTicSlots.size(); ++i) {
        const uint32_t slot = _freeTicSlots[i];
        if (_freeTicSlots[i + count - 1u] == slot + count - 1u) {
            _freeTicSlots.erase(_freeTicSlots.begin() + i, _freeTicSlots.begin() + i + count);
            return slot;
        }
    }
    return 0u;
}

- (void)registerBuffer:(NVMTLBuffer *)buffer address:(uint64_t)address {
    const uint64_t length = buffer.length;
    if (!address || !length)
        return;
    std::lock_guard<std::mutex> lock(_addressLock);
    _longestAddressRange = std::max(_longestAddressRange, length);
    _addressRanges.emplace(address, NVMTLAddressRange {length, (__bridge const void *)buffer, buffer});
}

- (void)unregisterBuffer:(const void *)buffer address:(uint64_t)address {
    std::lock_guard<std::mutex> lock(_addressLock);
    auto range = _addressRanges.equal_range(address);
    for (auto it = range.first; it != range.second; ++it) {
        if (it->second.owner == buffer) {
            _addressRanges.erase(it);
            return;
        }
    }
}

- (nullable NVMTLBuffer *)bufferForGpuAddress:(uint64_t)address offset:(NSUInteger *)offset {
    // Declared before the lock: the last release of a buffer re-enters unregisterBuffer.
    NVMTLBuffer *found = nil;
    std::vector<NVMTLBuffer *> shorter;
    uint64_t start = 0u;
    uint64_t length = 0u;
    std::lock_guard<std::mutex> lock(_addressLock);
    for (auto it = _addressRanges.upper_bound(address); it != _addressRanges.begin();) {
        --it;
        const uint64_t distance = address - it->first;
        if (distance >= _longestAddressRange || (found && it->first != start))
            break;
        // Aliased heap buffers can share a start. Prefer the one with the most room.
        if (distance >= it->second.length || it->second.length <= length)
            continue;
        NVMTLBuffer *candidate = it->second.buffer;
        if (!candidate)
            continue;
        if (found)
            shorter.push_back(found);
        found = candidate;
        start = it->first;
        length = it->second.length;
        *offset = static_cast<NSUInteger>(distance);
    }
    return found;
}

- (void)registerDescriptorObject:(id)object handle:(uint32_t)handle {
    if (!object || !handle)
        return;
    std::lock_guard<std::mutex> lock(_addressLock);
    _descriptorObjects[handle].object = object;
}

- (void)unregisterDescriptorHandle:(uint32_t)handle {
    std::lock_guard<std::mutex> lock(_addressLock);
    _descriptorObjects.erase(handle);
}

- (nullable id)descriptorObjectForHandle:(uint32_t)handle {
    id found = nil;
    std::lock_guard<std::mutex> lock(_addressLock);
    auto it = _descriptorObjects.find(handle);
    if (it != _descriptorObjects.end())
        found = it->second.object;
    return found;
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

- (void)copyTicSlot:(uint32_t)source toSlot:(uint32_t)target {
    if (!source || !target || source >= kTicPoolCapacity || target >= kTicPoolCapacity)
        return;
    std::lock_guard<std::mutex> lock(_poolLock);
    if (![self ensureDescriptorPoolLocked] || !_descriptorCpu)
        return;
    uint8_t *pool = _descriptorCpu + kTicPoolOffset;
    memcpy(pool + target * NVMTL_TIC_SIZE, pool + source * NVMTL_TIC_SIZE, NVMTL_TIC_SIZE);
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
                                  length:(size_t)totalBytes {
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
    if (!blit)
        return MTLCommandBufferStatusError;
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
    return status == MTLCommandBufferStatusCompleted && cb.error ? MTLCommandBufferStatusError : status;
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

- (NVMTLShaderCodeSlice)uploadShaderResult:(const NVAirShaderResult *)result includeSph:(BOOL)includeSph {
    NVMTLShaderCodeSlice slice {};
    if (!result || !result->code || result->code_size == 0u || (result->rodata_size && !result->rodata)) {
        return slice;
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
        return slice;
    const size_t reserved = alignUp(totalBytes, NVAIR_SHADER_ALIGNMENT);
    const size_t hash =
        std::hash<std::string_view> {}({reinterpret_cast<const char *>(result->code), result->code_size});
    std::shared_ptr<NVMTLShaderUpload> upload;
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
            return upload->generation == self.liveChannelResetGeneration ? upload->slice : slice;
        }
        try {
            // A failed copy must be able to return its range without allocating.
            _freeShaderRanges.reserve(_freeShaderRanges.size() + _pendingUploads.size() + 1);
            upload = std::make_shared<NVMTLShaderUpload>();
            upload->image.resize(totalBytes);
        } catch (const std::bad_alloc &) {
            return slice;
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
            const size_t slabBytes = alignUp(std::max(reserved, kShaderSlabSize), 2u * 1024u * 1024u);
            targetOff = 0;
            targetPrivate = YES;
            targetSlab = [[NVMTLBuffer alloc] initWithDevice:self
                                                      length:slabBytes
                                                     options:MTLResourceStorageModePrivate
                                                       bytes:nullptr
                                                      noCopy:NO
                                                 deallocator:nil];
            if (!targetSlab.gpuAddress) {
                targetPrivate = NO;
                targetSlab = [[NVMTLBuffer alloc] initWithDevice:self
                                                          length:slabBytes
                                                         options:MTLResourceStorageModeShared
                                                           bytes:nullptr
                                                          noCopy:NO
                                                     deallocator:nil];
                if (!targetSlab.contents || !targetSlab.gpuAddress)
                    return slice;
            }
        }
        if (targetPrivate) {
            stage = [self acquireTransientSlabMinBytes:totalBytes];
            if (!stage.contents || !stage.gpuAddress || stage.length < totalBytes)
                return slice;
        }
        if (!appendCommandRecord(_pendingUploads, upload)) {
            [self recycleTransientSlab:stage];
            return slice;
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

    const auto status = targetPrivate ? [self copyShaderFrom:stage to:targetSlab offset:targetOff length:totalBytes]
                                      : MTLCommandBufferStatusCompleted;
    const bool retired = status == MTLCommandBufferStatusCompleted || status == MTLCommandBufferStatusError;
    if (stage && retired)
        [self recycleTransientSlab:stage];

    {
        std::lock_guard<std::mutex> lock(_poolLock);
        _pendingUploads.erase(std::find(_pendingUploads.begin(), _pendingUploads.end(), upload));
        if (status == MTLCommandBufferStatusCompleted && upload->generation == self.liveChannelResetGeneration) {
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
    const uint32_t idx = static_cast<uint32_t>(kind);
    if (idx >= NVAIR_BUILTIN_COUNT || !_airCompiler) {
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
        _persistentSlabs = [[NSMutableArray alloc] init];
    }
    if ((align & (align - 1u)) ||
        _persistentCursor > SIZE_MAX - (align - 1u) ||
        size > SIZE_MAX - (kPersistentSlabAlignment - 1u)) {
        return out;
    }
    size_t off = alignUp(_persistentCursor, align);
    if (!_activePersistentSlab || off > _persistentCap || size > _persistentCap - off) {
        size_t slabBytes = alignUp(size > kPersistentSlabBytes ? size : kPersistentSlabBytes, kPersistentSlabAlignment);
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
    NVMTLGpuSlabAlloc slot = [self allocPersistentGpuBytes:sizeof(*data) align:kNVMTLSlabAlignment];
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

- (NVMTLBuffer *)publishRenderTemplate:(NVMTLRenderTemplateRecord)record {
    std::lock_guard<std::mutex> lock(_poolLock);
    for (NVMTLBuffer *buffer in _persistentSlabs) {
        const uint64_t base = buffer.gpuAddress;
        const NSUInteger size = buffer.length;
        if (base &&
            record.gpuVa >= base &&
            size >= NV_ICB_RENDER_TMPL_BYTES &&
            record.gpuVa - base <= size - NV_ICB_RENDER_TMPL_BYTES) {
            if (_renderTemplates.size() == _renderTemplates.max_size())
                return nil;
            try {
                _renderTemplates.push_back(record);
            } catch (const std::bad_alloc &) {
                return nil;
            }
            return buffer;
        }
    }
    return nil;
}

- (NVMTLRenderTemplateSnapshot)renderTemplateSnapshot {
    std::lock_guard<std::mutex> lock(_poolLock);
    return {_renderTemplates, [_persistentSlabs copy], [_shaderSlabs copy]};
}

- (nullable NVMTLBuffer *)acquireTransientSlabMinBytes:(size_t)minBytes NS_RETURNS_RETAINED {
    if (minBytes > SIZE_MAX - 4095u) {
        return nil;
    }
    const size_t wantBytes = alignUp(std::max(minBytes, kTransientSlabBytes), kNVMTLPageBytes);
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
            _freeTransientBytes = (_freeTransientBytes >= bestCap) ? (_freeTransientBytes - bestCap) : 0u;
            return candidate;
        }
    }
    // The CPU writes these bytes in small pieces and the GPU reads them once. Through BAR1 the next locked instruction
    // waits for each piece to cross PCIe, so commands and constants stay in cached memory that the GPU snoops.
    NVMTLBuffer *slab =
        [[NVMTLBuffer alloc] initWithDevice:self
                                     length:wantBytes
                                    options:MTLResourceStorageModeShared
                                      bytes:nullptr
                                     noCopy:NO
                                deallocator:nil];
    return [slab contents] && [slab gpuAddress] ? slab : nil;
}

- (void)scheduleIdleTrimLocked {
    if (_freeTransientBytes <= kIdleTransientBytes || _inFlightCommandBuffers.load(std::memory_order_acquire))
        return;
    _transientTrimDeadline = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + NSEC_PER_SEC;
    if (!_transientTrimScheduled)
        [self scheduleTransientTrimAfter:NSEC_PER_SEC];
}

- (void)scheduleTransientTrimAfter:(int64_t)delay {
    _transientTrimScheduled = true;
    __weak NVMTLDevice *weakSelf = self;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, delay), dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        [weakSelf trimIdleTransientSlabs];
    });
}

- (void)trimIdleTransientSlabs {
    NSMutableArray<NVMTLBuffer *> *evicted = nil;
    {
        std::lock_guard<std::mutex> lock(_transientPoolLock);
        _transientTrimScheduled = false;
        if (_freeTransientBytes <= kIdleTransientBytes ||
            _inFlightCommandBuffers.load(std::memory_order_acquire) != 0u) {
            return;
        }
        const uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (now < _transientTrimDeadline) {
            [self scheduleTransientTrimAfter:static_cast<int64_t>(_transientTrimDeadline - now)];
            return;
        }
        evicted = [[NSMutableArray alloc] initWithCapacity:_freeTransientSlabs.count];
        size_t kept = 0u;
        for (NSUInteger i = _freeTransientSlabs.count; i > 0u; --i) {
            NVMTLBuffer *slab = _freeTransientSlabs[i - 1u];
            if (kept < kIdleTransientBytes && slab.length == kTransientSlabBytes) {
                kept += kTransientSlabBytes;
                continue;
            }
            [evicted addObject:slab];
            [_freeTransientSlabs removeObjectAtIndex:i - 1u];
        }
        _freeTransientBytes = kept;
    }
    // Release the slabs outside the pool lock.
    [evicted removeAllObjects];
}

- (void)recycleTransientSlabLocked:(NVMTLBuffer *)slab {
    const NSUInteger bytes = slab.length;
    if (!bytes || bytes > kTransientMaxSlabBytes) {
        return;
    }
    if (_freeTransientBytes <= kActiveTransientBytes && bytes <= kActiveTransientBytes - _freeTransientBytes) {
        [_freeTransientSlabs addObject:slab];
        _freeTransientBytes += bytes;
    }
}

- (void)recycleTransientSlab:(nullable NVMTLBuffer *)slab {
    if (slab) {
        std::lock_guard<std::mutex> lock(_transientPoolLock);
        [self recycleTransientSlabLocked:slab];
        [self scheduleIdleTrimLocked];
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
    [self scheduleIdleTrimLocked];
}

- (void)commandBufferDidCommit {
    _inFlightCommandBuffers.fetch_add(1u, std::memory_order_acq_rel);
}

- (void)commandBufferDidComplete {
    const uint32_t prev = _inFlightCommandBuffers.fetch_sub(1u, std::memory_order_acq_rel);
    if (prev != 1u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_transientPoolLock);
    [self scheduleIdleTrimLocked];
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
- (BOOL)supportsRaytracingFromRender {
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
- (BOOL)supportsSparseTextures {
    return NO;
}
- (BOOL)supportsSparseDepthAttachments {
    return NO;
}
- (BOOL)supportsSparseHeaps {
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
    case MTLGPUFamilyMetal4:
        return YES;
    default:
        return NO;
    }
}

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

- (nullable id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function {
    if (function.functionType != MTLFunctionTypeVisible || function.device != static_cast<id<MTLDevice>>(self))
        return nil;
    return static_cast<id<MTLFunctionHandle>>(
        [[NVMTLFunctionHandle alloc] initWithFunction:function
                                               device:self
                                           functionId:visibleFunctionId(function)]);
}

- (nullable id<MTLTextureViewPool>)newTextureViewPoolWithDescriptor:(MTLResourceViewPoolDescriptor *)descriptor
                                                              error:(NSError *_Nullable *_Nullable)error
    API_AVAILABLE(macos(26.0)) {
    return NVMTL4CreateTextureViewPool(self, descriptor, error);
}

- (BOOL)supportsPlacementSparse {
    return NO;
}
- (BOOL)supportsMTL4CommandQueue {
    return YES;
}
- (BOOL)supportsMTL4Compiler {
    return YES;
}
- (BOOL)supportsMTL4ComputeCommandEncoder {
    return YES;
}
- (BOOL)supportsMTL4RenderCommandEncoder {
    return YES;
}
- (BOOL)supportsMTL4CommandAllocator {
    return YES;
}
- (BOOL)supportsMTL4Counters {
    return YES;
}
- (BOOL)supportsMTL4PSOSpecialization {
    return YES;
}
- (BOOL)supportsMTL4LateBoundRenderTargets {
    return YES;
}
- (BOOL)supportsTensors {
    return YES;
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
            descriptor:descriptor
              pipeline:nil
                 stage:NVAIR_STAGE_UNKNOWN]);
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
