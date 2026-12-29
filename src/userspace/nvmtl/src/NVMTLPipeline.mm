//
// NVMTLPipeline.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "NVMTLReflection.hpp"
#import <objc/message.h>
#import <os/log.h>

#include "clc797sph.h"
#include "drf.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_set>

static uint8_t colorWriteMask(MTLColorWriteMask mask) {
    return ((mask & MTLColorWriteMaskRed) ? NVMTL_WRITE_RED : 0) |
           ((mask & MTLColorWriteMaskGreen) ? NVMTL_WRITE_GREEN : 0) |
           ((mask & MTLColorWriteMaskBlue) ? NVMTL_WRITE_BLUE : 0) |
           ((mask & MTLColorWriteMaskAlpha) ? NVMTL_WRITE_ALPHA : 0);
}

// Matches MTLRenderPipelineReflectionInternal::_flags bit layout.
static constexpr uint64_t kNVMTLRenderUsageFragWritesDepth = (1ull << 2);
static constexpr uint64_t kNVMTLRenderUsageVertRegSpill = (1ull << 3);
static constexpr uint64_t kNVMTLRenderUsageFragRegSpill = (1ull << 4);
static constexpr uint64_t kNVMTLRenderUsageVertWritesPointSize = (1ull << 7);

static MTLFunctionType toMtlFunctionType(NVAirStage stage) {
    switch (stage) {
    case NVAIR_STAGE_VERTEX:
        return MTLFunctionTypeVertex;
    case NVAIR_STAGE_FRAGMENT:
        return MTLFunctionTypeFragment;
    case NVAIR_STAGE_COMPUTE:
        return MTLFunctionTypeKernel;
    case NVAIR_STAGE_OBJECT:
        return MTLFunctionTypeObject;
    case NVAIR_STAGE_MESH:
        return MTLFunctionTypeMesh;
    default:
        return MTLFunctionTypeKernel;
    }
}

static bool validFunctionStage(id<MTLFunction> fn, MTLFunctionType expected, NSError **error) {
    if (!fn || fn.functionType == expected)
        return true;
    if (error) {
        *error = [NSError
            errorWithDomain:@"NVMTLDriver"
                       code:NVAIR_ERR_INVALID_ARG
                   userInfo:@ {NSLocalizedDescriptionKey : @"Function type does not match the pipeline stage"}];
    }
    return false;
}

static bool validRasterSampleCount(NVMTLDevice *device, NSUInteger count, NSError **error) {
    if ([device supportsSampleCount:count])
        return true;
    if (error)
        *error = [NSError errorWithDomain:@"NVMTLDriver"
                                     code:NVAIR_ERR_INVALID_ARG
                                 userInfo:@ {NSLocalizedDescriptionKey : @"Unsupported raster sample count"}];
    return false;
}

template <typename Descriptor>
static bool renderTargetFormats(const NVMTLDeviceInfo *hw,
                                Descriptor *descriptor,
                                NVAirRenderTargetFormats &formats,
                                NSError **error) {
    auto record = [&](MTLPixelFormat format, uint16_t &slot, bool color) {
        NVMTLFormatInfo info {};
        if (format > UINT16_MAX ||
            (format != MTLPixelFormatInvalid &&
             (!nvmtl_format_lookup_for_device(hw, format, &info) || (color && !info.rt_format)))) {
            if (error)
                *error = [NSError errorWithDomain:@"NVMTLDriver"
                                             code:NVAIR_ERR_INVALID_ARG
                                         userInfo:@ {NSLocalizedDescriptionKey : @"Invalid attachment pixel format"}];
            return false;
        }
        slot = static_cast<uint16_t>(format);
        return true;
    };
    for (unsigned i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i)
        if (!record(descriptor.colorAttachments[i].pixelFormat, formats.color[i], true))
            return false;
    return record(descriptor.depthAttachmentPixelFormat, formats.depth, false) &&
           record(descriptor.stencilAttachmentPixelFormat, formats.stencil, false);
}

static bool validRenderStages(MTLRenderPipelineDescriptor *descriptor, NSError **error) {
    if (descriptor.isTessellationFactorScaleEnabled && descriptor.supportIndirectCommandBuffers) {
        if (error)
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_INVALID_ARG
                                     userInfo:@ {
                                         NSLocalizedDescriptionKey :
                                             @"Indirect command buffers cannot use tessellation factor scaling"
                                     }];
        return false;
    }
    return validFunctionStage(descriptor.vertexFunction, MTLFunctionTypeVertex, error) &&
           validFunctionStage(descriptor.fragmentFunction, MTLFunctionTypeFragment, error);
}

static bool validRenderStages(MTLMeshRenderPipelineDescriptor *descriptor, NSError **error) {
    if (descriptor.maxTotalThreadsPerObjectThreadgroup > NVAIR_MAX_WORKGROUP_THREADS ||
        descriptor.maxTotalThreadsPerMeshThreadgroup > NVAIR_MAX_WORKGROUP_THREADS) {
        if (error)
            *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorCompileFailure userInfo:nil];
        return false;
    }
    return validFunctionStage(descriptor.objectFunction, MTLFunctionTypeObject, error) &&
           validFunctionStage(descriptor.meshFunction, MTLFunctionTypeMesh, error) &&
           validFunctionStage(descriptor.fragmentFunction, MTLFunctionTypeFragment, error);
}

static NVMTLBlendOp toHwBlendOp(MTLBlendOperation op) {
    switch (op) {
    case MTLBlendOperationSubtract:
        return NVMTL_BLEND_OP_SUBTRACT;
    case MTLBlendOperationReverseSubtract:
        return NVMTL_BLEND_OP_REVERSE_SUBTRACT;
    case MTLBlendOperationMin:
        return NVMTL_BLEND_OP_MIN;
    case MTLBlendOperationMax:
        return NVMTL_BLEND_OP_MAX;
    case MTLBlendOperationAdd:
    default:
        return NVMTL_BLEND_OP_ADD;
    }
}

static NVMTLBlendFactor toHwBlendFactor(MTLBlendFactor f) {
    switch (f) {
    case MTLBlendFactorZero:
        return NVMTL_BLEND_ZERO;
    case MTLBlendFactorOne:
        return NVMTL_BLEND_ONE;
    case MTLBlendFactorSourceColor:
        return NVMTL_BLEND_SRC_COLOR;
    case MTLBlendFactorOneMinusSourceColor:
        return NVMTL_BLEND_ONE_MINUS_SRC_COLOR;
    case MTLBlendFactorSourceAlpha:
        return NVMTL_BLEND_SRC_ALPHA;
    case MTLBlendFactorOneMinusSourceAlpha:
        return NVMTL_BLEND_ONE_MINUS_SRC_ALPHA;
    case MTLBlendFactorDestinationColor:
        return NVMTL_BLEND_DST_COLOR;
    case MTLBlendFactorOneMinusDestinationColor:
        return NVMTL_BLEND_ONE_MINUS_DST_COLOR;
    case MTLBlendFactorDestinationAlpha:
        return NVMTL_BLEND_DST_ALPHA;
    case MTLBlendFactorOneMinusDestinationAlpha:
        return NVMTL_BLEND_ONE_MINUS_DST_ALPHA;
    case MTLBlendFactorSourceAlphaSaturated:
        return NVMTL_BLEND_SRC_ALPHA_SATURATE;
    case MTLBlendFactorBlendColor:
        return NVMTL_BLEND_BLEND_COLOR;
    case MTLBlendFactorOneMinusBlendColor:
        return NVMTL_BLEND_ONE_MINUS_BLEND_COLOR;
    case MTLBlendFactorBlendAlpha:
        return NVMTL_BLEND_BLEND_ALPHA;
    case MTLBlendFactorOneMinusBlendAlpha:
        return NVMTL_BLEND_ONE_MINUS_BLEND_ALPHA;
    case MTLBlendFactorSource1Color:
        return NVMTL_BLEND_SRC1_COLOR;
    case MTLBlendFactorOneMinusSource1Color:
        return NVMTL_BLEND_ONE_MINUS_SRC1_COLOR;
    case MTLBlendFactorSource1Alpha:
        return NVMTL_BLEND_SRC1_ALPHA;
    case MTLBlendFactorOneMinusSource1Alpha:
        return NVMTL_BLEND_ONE_MINUS_SRC1_ALPHA;
    default:
        return NVMTL_BLEND_ONE;
    }
}

@protocol NVMTLFunctionConstantValuesSPI <NSObject>
@optional
- (nullable NSArray *)newIndexedConstantArray;
- (nullable NSArray *)newNamedConstantArray;
@end

@protocol NVMTLConstantValueEntrySPI <NSObject>
@optional
- (NSUInteger)index;
- (nullable NSString *)name;
- (MTLDataType)dataType;
- (nullable const void *)data;
@end

static uint32_t functionConstantByteSize(MTLDataType dt) {
    switch (dt) {
    case MTLDataTypeBool:
    case MTLDataTypeChar:
    case MTLDataTypeUChar:
        return 1u;
    case MTLDataTypeBool2:
    case MTLDataTypeChar2:
    case MTLDataTypeUChar2:
    case MTLDataTypeShort:
    case MTLDataTypeUShort:
    case MTLDataTypeHalf:
        return 2u;
    case MTLDataTypeBool3:
    case MTLDataTypeChar3:
    case MTLDataTypeUChar3:
        return 3u;
    case MTLDataTypeBool4:
    case MTLDataTypeChar4:
    case MTLDataTypeUChar4:
    case MTLDataTypeShort2:
    case MTLDataTypeUShort2:
    case MTLDataTypeHalf2:
    case MTLDataTypeInt:
    case MTLDataTypeUInt:
    case MTLDataTypeFloat:
        return 4u;
    case MTLDataTypeShort3:
    case MTLDataTypeUShort3:
    case MTLDataTypeHalf3:
        return 6u;
    case MTLDataTypeShort4:
    case MTLDataTypeUShort4:
    case MTLDataTypeHalf4:
    case MTLDataTypeInt2:
    case MTLDataTypeUInt2:
    case MTLDataTypeFloat2:
    case MTLDataTypeLong:
    case MTLDataTypeULong:
        return 8u;
    case MTLDataTypeInt3:
    case MTLDataTypeUInt3:
    case MTLDataTypeFloat3:
        return 12u;
    case MTLDataTypeInt4:
    case MTLDataTypeUInt4:
    case MTLDataTypeFloat4:
    case MTLDataTypeLong2:
    case MTLDataTypeULong2:
        return 16u;
    default:
        return 0;
    }
}

static bool extractFunctionConstants(MTLFunctionConstantValues *values,
                                     id<MTLFunction> fn,
                                     NSData *payload,
                                     const char *entryName,
                                     std::vector<NVAirFunctionConstant> &out) {
    if (!values)
        return true;
    auto append = [&](id<NVMTLConstantValueEntrySPI> entry, NSUInteger index) {
        if (index > UINT32_MAX ||
            ![entry respondsToSelector:@selector(dataType)] ||
            ![entry respondsToSelector:@selector(data)])
            return false;
        const void *ptr = [entry data];
        NVAirFunctionConstant fc {};
        fc.index = static_cast<uint32_t>(index);
        fc.byte_size = functionConstantByteSize([entry dataType]);
        if (!ptr || !fc.byte_size || fc.byte_size > sizeof(fc.data))
            return false;
        memcpy(fc.data, ptr, fc.byte_size);
        out.push_back(fc);
        return true;
    };
    id<NVMTLFunctionConstantValuesSPI> spi = static_cast<id<NVMTLFunctionConstantValuesSPI>>(static_cast<id>(values));
    if ([spi respondsToSelector:@selector(newIndexedConstantArray)]) {
        for (id<NVMTLConstantValueEntrySPI> entry in [spi newIndexedConstantArray]) {
            if (![entry respondsToSelector:@selector(index)] || !append(entry, [entry index]))
                return false;
        }
    }

    NSArray *named = [spi respondsToSelector:@selector(newNamedConstantArray)] ? [spi newNamedConstantArray] : nil;
    if (named.count) {
        std::vector<const char *> names;
        NSDictionary<NSString *, MTLFunctionConstant *> *dictionary =
            [fn respondsToSelector:@selector(functionConstantsDictionary)] ? [fn functionConstantsDictionary] : nil;
        for (id<NVMTLConstantValueEntrySPI> entry in named) {
            if (![entry respondsToSelector:@selector(name)] || ![entry name])
                return false;
            if (!dictionary) {
                names.push_back([entry name].UTF8String);
                continue;
            }
            MTLFunctionConstant *meta = dictionary[[entry name]];
            if (meta && !append(entry, meta.index))
                return false;
        }
        if (!names.empty()) {
            std::vector<uint64_t> indices(names.size());
            if (nvair_resolve_constant_indices(
                    payload.bytes, payload.length, entryName, names.data(), names.size(), indices.data()) != NVAIR_OK)
                return false;
            for (size_t i = 0; i < indices.size(); ++i) {
                if (indices[i] != UINT64_MAX && !append(named[i], indices[i]))
                    return false;
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a.index < b.index; });
    return true;
}

static NSData *loadGLDBuiltinsBitcode(void) {
    static NSData *sData = nil;
    static dispatch_once_t sOnce;
    dispatch_once(&sOnce, ^{
        NSString *path =
            @"/System/Library/Extensions/AppleMetalOpenGLRenderer.bundle/Contents/Resources/GLDBuiltins.bc";
        NSData *d = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
        if (d && d.length >= 4u) {
            sData = d;
        }
    });
    return sData;
}

static bool payloadMayReferenceGLDBuiltins(NSData *payload) {
    if (!payload || payload.length < 4u) {
        return false;
    }
    const void *base = payload.bytes;
    const size_t len = payload.length;
    return memmem(base, len, "gld.", 4u) != nullptr ||
           memmem(base, len, "gld_", 4u) != nullptr ||
           memmem(base, len, "_impl", 5u) != nullptr ||
           memmem(base, len, "round_rt", 8u) != nullptr;
}

static void extractFunctionPayload(id<MTLFunction> fn,
                                   NSData *_Nullable *outPayload,
                                   BOOL *outIsMetallib,
                                   NSString *_Nullable *outEntryName,
                                   std::vector<NVAirFunctionConstant> &outConsts) {
    if (!fn) {
        return;
    }
    NSData *payload = nil;
    BOOL isMetallib = NO;
    NSString *entryName = [fn name];

    if ([fn isKindOfClass:[NVMTLFunction class]]) {
        NVMTLFunction *nvfn = static_cast<NVMTLFunction *>(fn);
        payload = nvfn.bitcodeData;
        isMetallib = nvfn.isMetallib;
        entryName = nvfn.name;
        if (nvfn.functionConstants) {
            outConsts = *nvfn.functionConstants;
        }
    } else {
        id<NVMTLFunctionBitcodeSPI> spi = static_cast<id<NVMTLFunctionBitcodeSPI>>(fn);
        const bool linked = fn.functionType == MTLFunctionTypeVisible || fn.functionType == MTLFunctionTypeIntersection;
        if (linked && [fn respondsToSelector:@selector(precompiledOutput)])
            payload = extractNSDataFromBitcodeObj([spi precompiledOutput]);
        if (!payload.length && [fn respondsToSelector:@selector(bitcodeData)])
            payload = extractNSDataFromBitcodeObj([spi bitcodeData]);
        if (!linked && !payload.length && [fn respondsToSelector:@selector(precompiledOutput)])
            payload = extractNSDataFromBitcodeObj([spi precompiledOutput]);
        if ([fn respondsToSelector:@selector(functionConstantValues)]) {
            id fcvObj = [spi functionConstantValues];
            if ([fcvObj isKindOfClass:[MTLFunctionConstantValues class]]) {
                if (!extractFunctionConstants(
                        static_cast<MTLFunctionConstantValues *>(fcvObj), fn, payload, entryName.UTF8String, outConsts))
                    return;
            }
        }
    }

    if (outPayload)
        *outPayload = payload;
    if (outIsMetallib)
        *outIsMetallib = isMetallib;
    if (outEntryName)
        *outEntryName = entryName;
}

static NSError *linkedFunctionError(NSString *message) {
    return [NSError errorWithDomain:MTLLibraryErrorDomain
                               code:MTLLibraryErrorCompileFailure
                           userInfo:@ {NSLocalizedDescriptionKey : message}];
}

static NSError *compileLinkedFunction(NVMTLDevice *device,
                                      id<MTLFunction> fn,
                                      MTLFunctionDescriptor *descriptor,
                                      NVMTLBinaryArchive *destination) {
    if (!descriptor.name.length ||
        ![fn respondsToSelector:@selector(precompiledOutput)] ||
        ![fn respondsToSelector:@selector(setPrecompiledOutput:)] ||
        fn.device != static_cast<id<MTLDevice>>(device) ||
        (fn.functionType != MTLFunctionTypeVisible && fn.functionType != MTLFunctionTypeIntersection) ||
        ![fn.name isEqualToString:descriptor.specializedName ?: descriptor.name] ||
        (destination && (![destination isKindOfClass:[NVMTLBinaryArchive class]] || destination.device != fn.device)))
        return linkedFunctionError(@"Invalid linked function, descriptor or destination archive");
    MTLFunctionOptions allowed = MTLFunctionOptionCompileToBinary;
    bool strict = false;
    if (@available(macOS 15.0, *)) {
        allowed |= MTLFunctionOptionStoreFunctionInMetalPipelinesScript | MTLFunctionOptionFailOnBinaryArchiveMiss;
        strict = (descriptor.options & MTLFunctionOptionFailOnBinaryArchiveMiss) && descriptor.binaryArchives.count;
    } else if (@available(macOS 14.0, *)) {
        allowed |= MTLFunctionOptionStoreFunctionInMetalScript;
    }
    if (@available(macOS 26.0, *)) {
        if (descriptor.options & MTLFunctionOptionCompileToBinary)
            allowed |= MTLFunctionOptionPipelineIndependent;
    }
    if (descriptor.options & ~allowed) {
#ifdef DEBUG
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            NSLog(@"NVMTLDriver unsupported linked function options %#lx",
                  (unsigned long)(descriptor.options & ~allowed));
        });
#endif
        return linkedFunctionError(@"Unsupported linked function options");
    }

    NSData *payload = nil;
    NSString *name = nil;
    std::vector<NVAirFunctionConstant> constants;
    extractFunctionPayload(fn, &payload, nullptr, &name, constants);
    if (!payload.length || !name.length || constants.size() > UINT32_MAX)
        return linkedFunctionError(@"Missing linked AIR or invalid function constants");

    // A linked unit is specialized AIR. NAK emits its machine code with the consuming pipeline.
    dispatch_data_t output = nil;
    NSMutableData *record = nil;
    if (destination || descriptor.binaryArchives.count) {
        const uint32_t header[] {
            NVAIR_CODEGEN_REVISION, static_cast<uint32_t>(fn.functionType), static_cast<uint32_t>(constants.size())};
        record = [[NSMutableData alloc] initWithBytes:header length:sizeof(header)];
        [record appendBytes:name.UTF8String length:strlen(name.UTF8String) + 1];
        [record appendBytes:constants.data() length:constants.size() * sizeof(NVAirFunctionConstant)];
        if (record.length > UINT32_MAX || payload.length > UINT32_MAX - record.length)
            return linkedFunctionError(@"Linked function exceeds the archive record limit");
        [record appendData:payload];
        for (id<MTLBinaryArchive> archive in descriptor.binaryArchives) {
            if (![archive isKindOfClass:[NVMTLBinaryArchive class]] || archive.device != fn.device)
                return linkedFunctionError(@"Invalid linked function archive");
            if (!output)
                output = [static_cast<NVMTLBinaryArchive *>(archive) linkedFunctionForRecord:record
                                                                                 payloadSize:payload.length];
        }
        if (!output && strict)
            return [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorUnexpectedElement
                       userInfo:@ {NSLocalizedDescriptionKey : @"Linked function missing from binary archive"}];
    }
    if (!nvair_visible_function_id(
            name.UTF8String, payload.bytes, payload.length, constants.data(), static_cast<uint32_t>(constants.size())))
        return linkedFunctionError(@"Invalid linked AIR definition or function constants");
    if (!output)
        output = dispatch_data_create(payload.bytes, payload.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    if (!output)
        return linkedFunctionError(@"Unable to retain linked AIR");
    if (destination)
        [destination storeLinkedFunctionRecord:record];
    id<NVMTLFunctionBitcodeSPI> spi = static_cast<id<NVMTLFunctionBitcodeSPI>>(fn);
    if (![spi precompiledOutput])
        [spi setPrecompiledOutput:output];
    return nil;
}

@implementation NVMTLDevice (VisibleFunctions)
- (void)compileVisibleFunction:(id<MTLFunction>)function
                withDescriptor:(MTLFunctionDescriptor *)descriptor
      destinationBinaryArchive:(NVMTLBinaryArchive *)archive
                         error:(NSError **)error {
    NSError *failure = compileLinkedFunction(self, function, descriptor, archive);
    if (error)
        *error = failure;
}

- (void)compileVisibleFunction:(id<MTLFunction>)function
                withDescriptor:(MTLFunctionDescriptor *)descriptor
                         error:(NSError **)error {
    [self compileVisibleFunction:function withDescriptor:descriptor destinationBinaryArchive:nil error:error];
}

- (void)compileVisibleFunction:(id<MTLFunction>)function
                withDescriptor:(MTLFunctionDescriptor *)descriptor
             completionHandler:(void (^)(NSError *))completion {
    NSError *failure = compileLinkedFunction(self, function, descriptor, nil);
    if (completion)
        completion(failure);
}
@end

static NSData *extractDynamicLibraryMtlb(id<MTLDynamicLibrary> dylib) {
    if (!dylib) {
        return nil;
    }
    if ([dylib isKindOfClass:[NVMTLDynamicLibrary class]]) {
        return static_cast<NVMTLDynamicLibrary *>(dylib).nvMetallibData;
    }
    SEL binSel = sel_registerName("binaryData");
    if ([dylib respondsToSelector:binSel]) {
        id obj = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(dylib, binSel);
        if ([obj isKindOfClass:[NSData class]] && static_cast<NSData *>(obj).length >= 4u) {
            return static_cast<NSData *>(obj);
        }
    }
    SEL airSel = sel_registerName("airData");
    if ([dylib respondsToSelector:airSel]) {
        id obj = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(dylib, airSel);
        if ([obj isKindOfClass:[NSData class]] && static_cast<NSData *>(obj).length >= 4u) {
            return static_cast<NSData *>(obj);
        }
    }
    return nil;
}

static uint64_t linkedFunctionId(NVMTLDevice *device, MTLLinkedFunctions *linked, id<MTLFunction> fn) {
    if (!fn ||
        !linked ||
        fn.device != static_cast<id<MTLDevice>>(device) ||
        (fn.functionType != MTLFunctionTypeVisible && fn.functionType != MTLFunctionTypeIntersection) ||
        [linked.privateFunctions containsObject:fn])
        return 0;
    bool exported = [linked.functions containsObject:fn] || [linked.binaryFunctions containsObject:fn];
    if (!exported) {
        for (NSString *group in linked.groups) {
            if ([linked.groups[group] containsObject:fn]) {
                exported = true;
                break;
            }
        }
    }
    if (!exported)
        return 0;
    NSData *payload = nil;
    BOOL isMetallib = NO;
    NSString *entryName = nil;
    std::vector<NVAirFunctionConstant> fconsts;
    extractFunctionPayload(fn, &payload, &isMetallib, &entryName, fconsts);
    if (!entryName.length || !payload.length)
        return 0;
    return nvair_visible_function_id(entryName.UTF8String,
                                     payload.bytes,
                                     payload.length,
                                     fconsts.empty() ? nullptr : fconsts.data(),
                                     static_cast<uint32_t>(fconsts.size()));
}

@interface MTLComputePipelineDescriptor (NVMTLOpenCL)
@property(nonatomic, readonly) BOOL openCLModeEnabled;
@end

static BOOL usesOpenCL(MTLComputePipelineDescriptor *descriptor) {
    return [descriptor respondsToSelector:@selector(openCLModeEnabled)] && descriptor.openCLModeEnabled;
}

static bool readGLVertexVariant(NVMTLFunction *fn, NVAirCompileOptions &opts) {
    NSData *data = fn.pluginData;
    constexpr uint8_t vertexVariant = 1u;
    if (fn.functionType != MTLFunctionTypeVertex || fn.bitcodeType != vertexVariant || !data.length) {
        return true;
    }
    // The vertex key ends with a count and a vec4 base followed by tagged uniform offsets.
    constexpr size_t header = 128u;
    if (data.length < header) {
        return false;
    }
    const auto *bytes = static_cast<const uint8_t *>(data.bytes);
    uint16_t count, base;
    memcpy(&count, bytes + header - sizeof(base) - sizeof(count), sizeof(count));
    memcpy(&base, bytes + header - sizeof(base), sizeof(base));
    if (data.length != header + count * sizeof(uint32_t)) {
        return false;
    }
    if (count) {
        uint32_t first;
        memcpy(&first, bytes + header, sizeof(first));
        if (first == 0u) {
            if (base == UINT16_MAX) {
                return false;
            }
            opts.gl_point_size_slot = base + 1u;
        }
    }
    return true;
}

struct NVMTLLinkedFunction {
    uint64_t functionId;
    MTLFunctionType type;
};
using NVMTLLinkedFunctions = std::unordered_map<std::string, NVMTLLinkedFunction>;

struct NVMTLAirInput {
    NVAirCompileOptions opts {};
    NSData *payload = nil;
    BOOL isMetallib = NO;
    NSString *entryName = nil;
    std::vector<NVAirFunctionConstant> fconsts;
    NSMutableArray<NSData *> *linkedPayloads = [[NSMutableArray alloc] init];
    NSMutableArray<NSString *> *linkedNames = [[NSMutableArray alloc] init];
    std::vector<std::vector<NVAirFunctionConstant>> linkedConsts;
    std::vector<NVAirLinkedFunction> linkedEntries;
};

static bool prepareAirInput(NVMTLAirInput &input,
                            id<MTLFunction> fn,
                            MTLLinkedFunctions *linkedFunctions,
                            NSArray<id<MTLDynamicLibrary>> *preloadedLibraries,
                            NVMTLLinkedFunctions *outFunctionsByName,
                            NSError **error) {
    auto &[opts, payload, isMetallib, entryName, fconsts, linkedPayloads, linkedNames, linkedConsts, linkedEntries] =
        input;
    NSData *data = nil;
    NSString *name = nil;
    extractFunctionPayload(fn, &data, &isMetallib, &name, fconsts);
    payload = data;
    entryName = name;

    if (!payload || payload.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_PARSE_BITCODE
                                     userInfo:@ {NSLocalizedDescriptionKey : @"Function has no AIR bitcode payload"}];
        }
        return false;
    }

    const BOOL isGLIR = [fn isKindOfClass:[NVMTLFunction class]] && static_cast<NVMTLFunction *>(fn).isGLIR;
    if (isGLIR && !readGLVertexVariant(static_cast<NVMTLFunction *>(fn), opts)) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_PARSE_BITCODE
                                     userInfo:@ {NSLocalizedDescriptionKey : @"Invalid GL vertex variant"}];
        }
        return false;
    }
    if (!isGLIR && entryName.length > 0u) {
        opts.entry_name = entryName.UTF8String;
    }
    if (!fconsts.empty()) {
        opts.function_constants = fconsts.data();
        opts.num_function_constants = static_cast<uint32_t>(fconsts.size());
    }

    std::unordered_set<uint64_t> seenFuncIds;

    if (linkedFunctions) {
        NSMutableArray<id<MTLFunction>> *allLinked = [NSMutableArray array];
        if (linkedFunctions.functions.count > 0u) {
            [allLinked addObjectsFromArray:linkedFunctions.functions];
        }
        if (linkedFunctions.privateFunctions.count > 0u) {
            [allLinked addObjectsFromArray:linkedFunctions.privateFunctions];
        }
        if (linkedFunctions.binaryFunctions.count > 0u) {
            for (id<MTLFunction> binary in linkedFunctions.binaryFunctions) {
                if (![binary respondsToSelector:@selector(options)] ||
                    !(binary.options & MTLFunctionOptionCompileToBinary) ||
                    (binary.functionType != MTLFunctionTypeVisible &&
                     binary.functionType != MTLFunctionTypeIntersection) ||
                    ![binary respondsToSelector:@selector(precompiledOutput)] ||
                    ![static_cast<id<NVMTLFunctionBitcodeSPI>>(binary) precompiledOutput]) {
                    if (error)
                        *error = linkedFunctionError(@"Expected a compiled binary function");
                    return false;
                }
            }
            [allLinked addObjectsFromArray:linkedFunctions.binaryFunctions];
        }
        if (linkedFunctions.groups.count > 0u) {
            for (NSString *gkey in linkedFunctions.groups) {
                NSArray<id<MTLFunction>> *garr = linkedFunctions.groups[gkey];
                if (garr.count > 0u) {
                    [allLinked addObjectsFromArray:garr];
                }
            }
        }
        for (id<MTLFunction> lf in allLinked) {
            NSData *lpayload = nil;
            NSString *lname = nil;
            std::vector<NVAirFunctionConstant> lconsts;
            extractFunctionPayload(lf, &lpayload, nullptr, &lname, lconsts);
            if (!lpayload.length || lf.device != fn.device) {
                if (error)
                    *error = linkedFunctionError(@"Invalid linked function payload or device");
                return false;
            }
            const char *cname = lname.length > 0u ? lname.UTF8String : "";
            const uint64_t fid = nvair_linked_function_key(cname,
                                                           lpayload.bytes,
                                                           lpayload.length,
                                                           lconsts.empty() ? nullptr : lconsts.data(),
                                                           static_cast<uint32_t>(lconsts.size()));
            if (!fid) {
                if (error)
                    *error = linkedFunctionError(@"Invalid linked function identity");
                return false;
            }
            if (lname.length > 0u && !seenFuncIds.insert(fid).second) {
                continue;
            }
            if (outFunctionsByName && cname[0] != '\0')
                outFunctionsByName->try_emplace(cname, NVMTLLinkedFunction {fid, lf.functionType});
            [linkedPayloads addObject:lpayload];
            [linkedNames addObject:(lname ? lname : @"")];
            linkedConsts.push_back(std::move(lconsts));
            NVAirLinkedFunction entry {};
            entry.name = (lname.length > 0u) ? linkedNames.lastObject.UTF8String : nullptr;
            entry.bitcode = lpayload.bytes;
            entry.bitcode_size = lpayload.length;
            entry.function_id = fid;
            linkedEntries.push_back(entry);
        }
    }

    if (preloadedLibraries.count > 0u) {
        for (id<MTLDynamicLibrary> dylib in preloadedLibraries) {
            NSData *mtlb = extractDynamicLibraryMtlb(dylib);
            if (!mtlb || mtlb.length < 4u) {
                continue;
            }
            uint32_t total = 0u;
            if (nvair_metallib_list(mtlb.bytes, mtlb.length, nullptr, 0u, &total) != NVAIR_OK || total == 0u) {
                continue;
            }
            std::vector<NVAirMetallibEntry> slices(total);
            uint32_t readCount = 0u;
            if (nvair_metallib_list(mtlb.bytes, mtlb.length, slices.data(), total, &readCount) != NVAIR_OK) {
                continue;
            }
            slices.resize(readCount);
            [linkedPayloads addObject:mtlb];
            for (const NVAirMetallibEntry &sl : slices) {
                if (sl.name[0] == '\0') {
                    continue;
                }
                const uint64_t fid = nvair_linked_function_key(sl.name, mtlb.bytes, mtlb.length, nullptr, 0u);
                if (!seenFuncIds.insert(fid).second) {
                    continue;
                }
                if (outFunctionsByName)
                    outFunctionsByName->try_emplace(sl.name, NVMTLLinkedFunction {fid, MTLFunctionTypeVisible});
                NSString *sname = [NSString stringWithUTF8String:sl.name];
                [linkedNames addObject:sname];
                linkedConsts.emplace_back();
                NVAirLinkedFunction entry {};
                entry.name = linkedNames.lastObject.UTF8String;
                entry.bitcode = mtlb.bytes;
                entry.bitcode_size = mtlb.length;
                entry.function_id = fid;
                linkedEntries.push_back(entry);
            }
        }
    }

    if (isGLIR && payloadMayReferenceGLDBuiltins(payload)) {
        NSData *gldBc = loadGLDBuiltinsBitcode();
        if (gldBc && gldBc.length >= 4u) {
            [linkedPayloads addObject:gldBc];
            linkedConsts.emplace_back();
            NVAirLinkedFunction entry {};
            entry.bitcode = gldBc.bytes;
            entry.bitcode_size = gldBc.length;
            linkedEntries.push_back(entry);
        }
    }

    for (size_t i = 0u; i < linkedEntries.size(); ++i) {
        if (!linkedConsts[i].empty()) {
            linkedEntries[i].function_constants = linkedConsts[i].data();
            linkedEntries[i].num_function_constants = static_cast<uint32_t>(linkedConsts[i].size());
        }
    }
    if (!linkedEntries.empty()) {
        opts.linked_functions = linkedEntries.data();
        opts.num_linked_functions = static_cast<uint32_t>(linkedEntries.size());
    }

    if (!isGLIR && !opts.opencl_mode) {
        auto referencesIntersection = [](NSData *data) {
            static constexpr char intersect[] = "air.intersect";
            static constexpr char query[] = "_intersection_query";
            return memmem(data.bytes, data.length, intersect, sizeof(intersect) - 1) ||
                   memmem(data.bytes, data.length, query, sizeof(query) - 1);
        };
        bool intersects = referencesIntersection(payload);
        for (NSData *library in linkedPayloads)
            intersects |= referencesIntersection(library);
        if (intersects) {
            NSData *runtime = static_cast<NVMTLDevice *>(fn.device).raytracingRuntime;
            opts.raytracing_runtime = runtime.bytes;
            opts.raytracing_runtime_size = runtime.length;
        }
    }

    const uint8_t *bytes = static_cast<const uint8_t *>(payload.bytes);
    if (!isMetallib && payload.length >= 4u && memcmp(bytes, "MTLB", 4u) == 0) {
        isMetallib = YES;
    }

    return true;
}

static NVAirShaderResult *compileAirInput(NVMTLDevice *device,
                                          id<MTLFunction> fn,
                                          const NVMTLAirInput &input,
                                          NSArray<id<MTLBinaryArchive>> *binaryArchives,
                                          MTLPipelineOption pipelineOptions,
                                          uint8_t *outCacheKey,
                                          NSError **error) {
    const auto &opts = input.opts;
    NSData *payload = input.payload;
    NSString *entryName = input.entryName;
    const BOOL isMetallib = input.isMetallib;
    uint8_t cacheKey[kNVMTLCacheKeyBytes] {};
    NVAirStage declared = NVAIR_STAGE_UNKNOWN;
    if (binaryArchives.count) {
        const auto status =
            nvair_archive_key(device.airCompiler, payload.bytes, payload.length, &opts, cacheKey, &declared);
        if (status != NVAIR_OK || (declared != NVAIR_STAGE_UNKNOWN && toMtlFunctionType(declared) != fn.functionType)) {
            if (error)
                *error = [NSError
                    errorWithDomain:@"NVMTLDriver"
                               code:status != NVAIR_OK ? status : NVAIR_ERR_UNSUPPORTED_IR
                           userInfo:@ {
                               NSLocalizedDescriptionKey : @"Invalid AIR entry or shader stage for pipeline function"
                           }];
            return nullptr;
        }
        if (outCacheKey)
            memcpy(outCacheKey, cacheKey, sizeof(cacheKey));
        for (id<MTLBinaryArchive> arch in binaryArchives) {
            if ([arch isKindOfClass:[NVMTLBinaryArchive class]]) {
                if (auto *hit = [static_cast<NVMTLBinaryArchive *>(arch) copyResultForKey:cacheKey]) {
                    if (!hit->reflection.requires_disjoint_buffers &&
                        toMtlFunctionType(hit->stage) == fn.functionType &&
                        nvair_entry_matches(&opts, declared, &hit->reflection))
                        return hit;
                    nvair_result_destroy(hit);
                }
            }
        }
    }

    if ((pipelineOptions & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorUnexpectedElement
                                     userInfo:@ {
                                         NSLocalizedDescriptionKey :
                                             [NSString stringWithFormat:@"Function '%@' not found in binary archives",
                                                                        entryName ? entryName : @""]
                                     }];
        }
        return nullptr;
    }

    NVAirShaderResult *result = nullptr;
    NVAirStatus st = isMetallib
                         ? nvair_compile_metallib(device.airCompiler, payload.bytes, payload.length, &opts, &result)
                         : nvair_compile_bitcode(device.airCompiler, payload.bytes, payload.length, &opts, &result);

    if (st == NVAIR_OK &&
        result &&
        (result->stage > NVAIR_STAGE_OBJECT ||
         result->stage != result->reflection.stage ||
         toMtlFunctionType(result->stage) != fn.functionType)) {
        st = NVAIR_ERR_UNSUPPORTED_IR;
    }
    if (st != NVAIR_OK || !result) {
        NSString *msg = (result && result->error_msg[0])
                            ? [NSString stringWithUTF8String:result->error_msg]
                            : [NSString stringWithFormat:@"AIR-to-NAK compilation failed (%d)", static_cast<int>(st)];
        if (result) {
            nvair_result_destroy(result);
        }
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:static_cast<NSInteger>(st)
                                     userInfo:@ {NSLocalizedDescriptionKey : msg}];
        }
        return nullptr;
    }

    if (outCacheKey)
        memcpy(outCacheKey, result->cache_key, sizeof(result->cache_key));
    return result;
}

static NVAirShaderResult *compileFunctionToAirEx(NVMTLDevice *device,
                                                 id<MTLFunction> fn,
                                                 MTLLinkedFunctions *_Nullable linkedFunctions,
                                                 NSArray<id<MTLDynamicLibrary>> *_Nullable preloadedLibraries,
                                                 NSArray<id<MTLBinaryArchive>> *_Nullable binaryArchives,
                                                 MTLPipelineOption pipelineOptions,
                                                 uint16_t maxThreadsPerGroup,
                                                 const uint16_t *_Nullable workgroupOverride,
                                                 BOOL hasObjectShader,
                                                 const NVAirStageIO *_Nullable prevStageOutputs,
                                                 uint32_t numPrevStageOutputs,
                                                 const uint32_t *_Nullable prevStagePrimOmap,
                                                 NVMTLLinkedFunctions *_Nullable outFunctionsByName,
                                                 uint8_t *_Nullable outCacheKey,
                                                 NSError *_Nullable *_Nullable error,
                                                 BOOL disableHwCbufs = NO,
                                                 BOOL nonuniform = NO,
                                                 BOOL openCL = NO,
                                                 uint32_t disjointMask = 0,
                                                 const NVAirStageInputLayout *stageInput = nullptr) {
    if (!device || !fn) {
        return nullptr;
    }

    NVMTLAirInput input;
    auto &opts = input.opts;
    opts.stage_input = stageInput;
    opts.fragment_interlock = fn.functionType == MTLFunctionTypeFragment && device.hwInfo->fragment_interlock;
    opts.cache_dir = device.shaderCacheDir;
    opts.max_total_threads_per_threadgroup = maxThreadsPerGroup;
    opts.disable_hw_cbufs = disableHwCbufs ? true : false;
    opts.nonuniform_dispatch = nonuniform;
    opts.assume_disjoint_ro_buffer_mask = disjointMask;
    opts.opencl_mode = openCL;
    opts.has_object_shader = hasObjectShader ? true : false;
    opts.prev_stage_outputs = prevStageOutputs;
    opts.num_prev_stage_outputs = numPrevStageOutputs;
    if (prevStagePrimOmap) {
        memcpy(opts.prev_stage_prim_omap, prevStagePrimOmap, sizeof(opts.prev_stage_prim_omap));
    }
    if (workgroupOverride && workgroupOverride[0] > 0u) {
        opts.workgroup_size_override[0] = workgroupOverride[0];
        opts.workgroup_size_override[1] = workgroupOverride[1] ? workgroupOverride[1] : 1u;
        opts.workgroup_size_override[2] = workgroupOverride[2] ? workgroupOverride[2] : 1u;
    }

    if (!prepareAirInput(input, fn, linkedFunctions, preloadedLibraries, outFunctionsByName, error))
        return nullptr;
    return compileAirInput(device, fn, input, binaryArchives, pipelineOptions, outCacheKey, error);
}

static bool layoutStride(NSUInteger value, bool constant, uint32_t &stride) {
    if (value != NSUIntegerMax && value >= NVAIR_ATTRIBUTE_STRIDE_DYNAMIC)
        return false;
    // MTLBufferLayoutStrideDynamic is NSUIntegerMax. The AIR layout reserves its 32-bit counterpart.
    stride = constant ? 0u : static_cast<uint32_t>(value);
    return true;
}

static bool computeInputLayout(MTLStageInputOutputDescriptor *sd, NVAirStageInputLayout &layout, bool &present) {
    for (unsigned i = 0; i < NV_ROOT_CBUF_MAX_BUFFERS; ++i) {
        MTLAttributeDescriptor *ad = sd.attributes[i];
        if (ad.format == MTLAttributeFormatInvalid)
            continue;
        if (ad.bufferIndex >= NV_ROOT_CBUF_MAX_BUFFERS || ad.offset > UINT32_MAX || ad.format > UINT32_MAX)
            return false;
        MTLBufferLayoutDescriptor *ld = sd.layouts[ad.bufferIndex];
        present = true;
        const bool constant = ld.stepFunction == MTLStepFunctionConstant;
        if ((!constant && (ld.stepFunction < MTLStepFunctionThreadPositionInGridX ||
                           ld.stepFunction > MTLStepFunctionThreadPositionInGridYIndexed)) ||
            ld.stepRate > UINT32_MAX)
            return false;
        auto &attr = layout.attributes[i];
        attr.buffer = static_cast<uint32_t>(ad.bufferIndex);
        attr.format = static_cast<uint32_t>(ad.format);
        attr.offset = static_cast<uint32_t>(ad.offset);
        if (!layoutStride(ld.stride, constant, attr.stride))
            return false;
        attr.step_rate = static_cast<uint32_t>(ld.stepRate ? ld.stepRate : 1u);
        attr.step = constant ? NVAIR_STEP_GRID_X
                             : NVAIR_STEP_GRID_X +
                                   static_cast<uint32_t>(ld.stepFunction - MTLStepFunctionThreadPositionInGridX);
        if (attr.step >= NVAIR_STEP_INDEXED_X) {
            if (sd.indexBufferIndex >= NV_ROOT_CBUF_MAX_BUFFERS || sd.indexType > MTLIndexTypeUInt32)
                return false;
            layout.index_buffer = static_cast<uint32_t>(sd.indexBufferIndex);
            layout.index_bytes = sd.indexType == MTLIndexTypeUInt16 ? sizeof(uint16_t) : sizeof(uint32_t);
        }
    }
    return true;
}

static NVAirShaderResult *compileFunctionToAir(NVMTLDevice *device,
                                               id<MTLFunction> fn,
                                               MTLLinkedFunctions *_Nullable linkedFunctions,
                                               NSArray<id<MTLDynamicLibrary>> *_Nullable preloadedLibraries,
                                               NSArray<id<MTLBinaryArchive>> *_Nullable binaryArchives,
                                               MTLPipelineOption pipelineOptions,
                                               uint16_t maxThreadsPerGroup,
                                               NVMTLLinkedFunctions *_Nullable outFunctionsByName,
                                               uint8_t *_Nullable outCacheKey,
                                               NSError *_Nullable *_Nullable error,
                                               BOOL disableHwCbufs = NO,
                                               BOOL nonuniform = NO,
                                               BOOL openCL = NO,
                                               const uint16_t *_Nullable requiredSize = nullptr,
                                               uint32_t disjointMask = 0,
                                               MTLStageInputOutputDescriptor *stageInput = nil) {
    NVAirStageInputLayout layout {};
    bool present = false;
    if (stageInput && !computeInputLayout(stageInput, layout, present)) {
        if (error)
            *error =
                [NSError errorWithDomain:@"NVMTLDriver"
                                    code:NVAIR_ERR_INVALID_ARG
                                userInfo:@ {NSLocalizedDescriptionKey : @"Invalid compute stage input descriptor"}];
        return nullptr;
    }
    return compileFunctionToAirEx(device,
                                  fn,
                                  linkedFunctions,
                                  preloadedLibraries,
                                  binaryArchives,
                                  pipelineOptions,
                                  maxThreadsPerGroup,
                                  requiredSize,
                                  NO,
                                  nullptr,
                                  0u,
                                  nullptr,
                                  outFunctionsByName,
                                  outCacheKey,
                                  error,
                                  disableHwCbufs,
                                  nonuniform,
                                  openCL,
                                  disjointMask,
                                  present ? &layout : nullptr);
}

static uint32_t readOnlyRenderBuffers(const NVAirReflection &refl, MTLVertexDescriptor *vertices) {
    if (refl.num_bindings > NVAIR_MAX_BINDINGS)
        return 0u;
    uint32_t reads = 0u;
    // Render AIR describes access per binding. The disjoint-buffer proof masks are compute-only.
    uint32_t writes = 0u;
    for (uint32_t i = 0; i < refl.num_bindings; ++i) {
        const auto &b = refl.bindings[i];
        if (nvair_is_indirect_binding(b.kind))
            return 0u;
        if (b.kind != NVAIR_BINDING_BUFFER)
            continue;
        if (b.slot >= NV_ROOT_CBUF_MAX_BUFFERS || b.array_size > 1u)
            return 0u;
        if (b.address_space == NVAIR_ADDRESS_SPACE_CONSTANT || b.access == NVAIR_ACCESS_READ)
            reads |= 1u << b.slot;
        else
            writes |= 1u << b.slot;
    }
    if (vertices) {
        for (NSUInteger i = 0; i < NVMTL_MAX_VERTEX_ATTRIBS; ++i) {
            MTLVertexAttributeDescriptor *attr = vertices.attributes[i];
            if (attr.format != MTLVertexFormatInvalid && attr.bufferIndex < NV_ROOT_CBUF_MAX_BUFFERS)
                reads |= 1u << attr.bufferIndex;
        }
    }
    return reads & ~writes;
}

static void copyReflectionHwCbufs(const NVAirReflection &refl,
                                  NVMTLStageHwCbufs *dst,
                                  MTLVertexDescriptor *vertices = nil) {
    memset(dst, 0, sizeof(*dst));
    dst->readOnlyBuffers = readOnlyRenderBuffers(refl, vertices);
    uint8_t n = refl.num_hw_cbufs;
    if (n > NV_MAX_HW_CBUFS) {
        n = NV_MAX_HW_CBUFS;
    }
    dst->num_cbufs = n;
    for (uint8_t i = 0u; i < n; ++i) {
        dst->slots[i] = refl.hw_cbuf_slots[i];
        dst->max_bytes[i] = refl.hw_cbuf_max_bytes[i];
    }
}

@interface NVMTLFunction ()
@property(nonatomic) MTLPatchType patchType;
@property(nonatomic) NSInteger patchControlPointCount;
@end

@implementation NVMTLFunction {
    NVMTLDevice *_nvDevice;
    NSString *_name;
    MTLFunctionType _functionType;
    NSData *_bitcodeData;
    BOOL _isMetallib;
    BOOL _isGLIR;
    NSData *_pluginData;
    NSData *_inputsDescription;
    uint8_t _bitcodeType;
    std::vector<NVAirFunctionConstant> _constants;
}

@synthesize label = _label;

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (id)device {
    return _nvDevice;
}
- (NSString *)name {
    return _name;
}
- (MTLFunctionType)functionType {
    return _functionType;
}
- (NSData *)bitcodeData {
    return _bitcodeData;
}
- (BOOL)isMetallib {
    return _isMetallib;
}
- (BOOL)isGLIR {
    return _isGLIR;
}
- (nullable NSData *)pluginData {
    return _pluginData;
}
- (nullable NSData *)inputsDescription {
    return _inputsDescription;
}
- (uint8_t)bitcodeType {
    return _bitcodeType;
}
- (const std::vector<NVAirFunctionConstant> *)functionConstants {
    return &_constants;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants {
    return [self initWithDevice:device
                           name:name
                          stage:stage
                    bitcodeData:bitcodeData
                     isMetallib:isMetallib
                         isGLIR:NO
              inputsDescription:nil
              functionConstants:constants];
}

- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
                        isGLIR:(BOOL)isGLIR
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants {
    return [self initWithDevice:device
                           name:name
                          stage:stage
                    bitcodeData:bitcodeData
                     isMetallib:isMetallib
                         isGLIR:isGLIR
              inputsDescription:nil
              functionConstants:constants];
}

- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
                        isGLIR:(BOOL)isGLIR
             inputsDescription:(nullable NSData *)inputsDescription
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants {
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _name = [name copy];
    _functionType = toMtlFunctionType(stage);
    _patchControlPointCount = -1;
    _bitcodeData = bitcodeData;
    _isMetallib = isMetallib;
    _isGLIR = isGLIR;
    _pluginData = nil;
    _inputsDescription = inputsDescription ? [inputsDescription copy] : nil;
    _bitcodeType = 0u;
    if (constants) {
        _constants = *constants;
    }
    return self;
}

- (nullable id<MTLFunction>)newFunctionWithPluginData:(nullable NSData *)pluginData bitcodeType:(uint8_t)bitcodeType {
    NVAirStage stage = NVAIR_STAGE_COMPUTE;
    if (_functionType == MTLFunctionTypeVertex) {
        stage = NVAIR_STAGE_VERTEX;
    } else if (_functionType == MTLFunctionTypeFragment) {
        stage = NVAIR_STAGE_FRAGMENT;
    } else if (_functionType == MTLFunctionTypeObject) {
        stage = NVAIR_STAGE_OBJECT;
    } else if (_functionType == MTLFunctionTypeMesh) {
        stage = NVAIR_STAGE_MESH;
    }
    NVMTLFunction *clone = [[NVMTLFunction alloc] initWithDevice:_nvDevice
                                                            name:_name
                                                           stage:stage
                                                     bitcodeData:_bitcodeData
                                                      isMetallib:_isMetallib
                                                          isGLIR:_isGLIR
                                               inputsDescription:_inputsDescription
                                               functionConstants:&_constants];
    if (!clone) {
        return nil;
    }
    NSData *pd = extractNSDataFromBitcodeObj(pluginData);
    clone->_pluginData = pd ? [pd copy] : nil;
    clone->_bitcodeType = bitcodeType;
    clone.patchType = _patchType;
    clone.patchControlPointCount = _patchControlPointCount;
    clone.label = _label;
    return static_cast<id<MTLFunction>>(clone);
}

- (nullable id)reflectionWithOptions:(MTLPipelineOption)options {
    if (!_nvDevice) {
        return nil;
    }
    NVAirShaderResult *res = compileFunctionToAir(
        _nvDevice, static_cast<id<MTLFunction>>(self), nil, nil, nil, options, 0u, nullptr, nullptr, nullptr);
    if (!res) {
        return nil;
    }
    MTLComputePipelineReflection *reflection = computeReflectionFromAir(_nvDevice, *res);
    nvair_result_destroy(res);
    return reflection;
}

- (nullable id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex {
    if (!_nvDevice || !_bitcodeData || _bitcodeData.length == 0u) {
        return nil;
    }
    NVAirArgBufferReflection *refl = nullptr;
    NVAirStatus st = nvair_reflect_arg_buffer(_bitcodeData.bytes,
                                              _bitcodeData.length,
                                              _isMetallib ? true : false,
                                              _name ? _name.UTF8String : nullptr,
                                              static_cast<uint32_t>(bufferIndex),
                                              &refl);
    if (st != NVAIR_OK || !refl) {
        return nil;
    }
    NVMTLIndirectArgumentBufferLayout *layout =
        [[NVMTLIndirectArgumentBufferLayout alloc] initWithAirReflection:refl layoutIndex:0u device:_nvDevice];
    nvair_arg_buffer_reflection_destroy(refl);
    if (!layout) {
        return nil;
    }
    return [_nvDevice newArgumentEncoderWithLayout:layout];
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
- (nullable id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex
                                                          reflection:(MTLAutoreleasedArgument *_Nullable)reflection {
    if (reflection) {
        *reflection = nil;
    }
    return [self newArgumentEncoderWithBufferIndex:bufferIndex];
}
#pragma clang diagnostic pop

@end

@implementation NVMTLLibrary {
    NVMTLDevice *_nvDevice;
    NSData *_metallibData;
    std::vector<NVAirMetallibEntry> _entries;
    NSArray<NSString *> *_functionNames;
}

@synthesize label = _label;

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (id)device {
    return _nvDevice;
}
- (NSArray<NSString *> *)functionNames {
    return _functionNames;
}
- (NSData *)metallibData {
    return _metallibData;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                           metallibData:(NSData *)data
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !data || data.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_PARSE_METALLIB
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid metallib payload"}];
        }
        return nil;
    }

    uint32_t total = 0u;
    NVAirStatus st = nvair_metallib_list(data.bytes, data.length, nullptr, 0u, &total);
    if (st != NVAIR_OK) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:static_cast<NSInteger>(st)
                                     userInfo:@{NSLocalizedDescriptionKey : @"Failed to parse metallib container"}];
        }
        return nil;
    }

    self = [super init];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _metallibData = [data copy];
    if (total > 0u) {
        _entries.resize(total);
        uint32_t readCount = 0u;
        st = nvair_metallib_list(_metallibData.bytes, _metallibData.length, _entries.data(), total, &readCount);
        if (st != NVAIR_OK) {
            if (error) {
                *error =
                    [NSError errorWithDomain:@"NVMTLDriver"
                                        code:static_cast<NSInteger>(st)
                                    userInfo:@{NSLocalizedDescriptionKey : @"Failed to enumerate metallib entries"}];
            }
            return nil;
        }
        _entries.resize(readCount);
    }

    NSMutableArray<NSString *> *names = [NSMutableArray arrayWithCapacity:_entries.size()];
    for (const NVAirMetallibEntry &e : _entries) {
        [names addObject:[NSString stringWithUTF8String:e.name]];
    }
    _functionNames = [names copy];
    return self;
}

- (nullable id<MTLFunction>)newFunctionWithName:(NSString *)functionName {
    return [self newFunctionWithName:functionName constantValues:nil error:nil];
}

- (nullable id<MTLFunction>)newFunctionWithName:(NSString *)name
                                 constantValues:(MTLFunctionConstantValues *)constantValues
                                          error:(NSError *_Nullable *_Nullable)error {
    if (!name) {
        return nil;
    }

    const char *target = name.UTF8String;
    for (const NVAirMetallibEntry &e : _entries) {
        if (strcmp(e.name, target) == 0) {
            std::vector<NVAirFunctionConstant> consts;
            if (!extractFunctionConstants(constantValues, nil, _metallibData, e.name, consts)) {
                if (error)
                    *error =
                        [NSError errorWithDomain:@"NVMTLDriver"
                                            code:NVAIR_ERR_INVALID_ARG
                                        userInfo:@{NSLocalizedDescriptionKey : @"Invalid Metal function constants"}];
                return nil;
            }
            NVMTLFunction *fn = [[NVMTLFunction alloc] initWithDevice:_nvDevice
                                                                 name:name
                                                                stage:e.stage
                                                          bitcodeData:_metallibData
                                                           isMetallib:YES
                                                    functionConstants:(consts.empty() ? nullptr : &consts)];
            fn.patchType = static_cast<MTLPatchType>(e.patch_type);
            if (e.patch_type)
                fn.patchControlPointCount = e.patch_points;
            return static_cast<id<MTLFunction>>(fn);
        }
    }

    if (error) {
        *error = [NSError errorWithDomain:@"NVMTLDriver"
                                     code:NVAIR_ERR_ENTRY_NOT_FOUND
                                 userInfo:@{
                                     NSLocalizedDescriptionKey :
                                         [NSString stringWithFormat:@"Function '%@' not found in library", name]
                                 }];
    }
    return nil;
}

@end

struct NVMTLMeshWgKey {
    uint16_t obj[3];
    uint16_t mesh[3];
    bool partial;
    bool operator==(const NVMTLMeshWgKey &o) const {
        return partial == o.partial &&
               obj[0] == o.obj[0] &&
               obj[1] == o.obj[1] &&
               obj[2] == o.obj[2] &&
               mesh[0] == o.mesh[0] &&
               mesh[1] == o.mesh[1] &&
               mesh[2] == o.mesh[2];
    }
};

static bool meshWorkgroup(MTLSize threads, const uint16_t defaults[3], bool fixed, uint16_t limit, uint16_t out[3]) {
    if (!threads.width) {
        memcpy(out, defaults, sizeof(uint16_t) * 3u);
        return true;
    }
    const NSUInteger y = threads.height ? threads.height : 1u;
    const NSUInteger z = threads.depth ? threads.depth : 1u;
    const uint32_t count = nvair_workgroup_threads(threads.width, y, z);
    if (!count || (limit && count > limit))
        return false;
    out[0] = static_cast<uint16_t>(threads.width);
    out[1] = static_cast<uint16_t>(y);
    out[2] = static_cast<uint16_t>(z);
    return !fixed || memcmp(out, defaults, sizeof(uint16_t) * 3u) == 0;
}

static bool uploadMeshStage(NVMTLDevice *device,
                            NVAirShaderResult *result,
                            NVMTLShaderBindHW &hw,
                            NVMTLMeshStage &stage,
                            NSError **error = nullptr) {
    if (!result)
        return false;
    std::unique_ptr<NVAirShaderResult, decltype(&nvair_result_destroy)> owner(result, nvair_result_destroy);
    const NVMTLShaderCodeSlice slice = [device uploadShaderResult:result includeSph:YES error:error];
    if (!slice.valid)
        return false;

    stage.buffer = slice.backingBuffer;
    stage.slm = result->slm_size;
    stage.crs = result->crs_size;
    copyReflectionHwCbufs(result->reflection, &stage.cbufs);
    hw.enabled = true;
    hw.hdr_gpu_va = slice.gpuVa;
    hw.rodata_gpu_va = slice.rodataGpuVa;
    hw.total_size = slice.totalSize;
    hw.num_gprs = slice.numGprs;
    hw.local_size = result->local_size[0] ? result->local_size[0] : NVAIR_WARP_SIZE;
    hw.smem_size = result->smem_size;
    if (result->stage == NVAIR_STAGE_OBJECT) {
        hw.payload_smem_size = result->task_payload_smem_size;
    } else {
        hw.gs_hdr_gpu_va = slice.gsHdrGpuVa;
        hw.has_gs_sph = result->has_gs_sph && slice.gsHdrGpuVa != 0u;
        hw.mesh_topology = result->mesh_topology;
        hw.max_vertices = result->mesh_max_vertices;
        hw.max_primitives = result->mesh_max_primitives;
        hw.writes_layer = result->writes_layer;
        hw.writes_point_size = result->writes_point_size;
        hw.clip_enable = result->clip_enable;
        hw.cull_enable = result->cull_enable;
    }
    return true;
}

struct NVMTLMeshVariantEntry {
    NVMTLMeshWgKey key;
    NVMTLRenderPipelineHW hw;
    NVMTLMeshBindings bindings;
};

static NSArray<id<MTLDynamicLibrary>> *meshPreloaded(MTLMeshRenderPipelineDescriptor *descriptor, SEL selector) {
    if (![descriptor respondsToSelector:selector])
        return nil;
    return reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(descriptor, selector);
}

static BOOL meshIndirectCommands(MTLMeshRenderPipelineDescriptor *descriptor) {
    if (@available(macOS 14.0, *)) {
        return [descriptor respondsToSelector:@selector(supportIndirectCommandBuffers)] &&
               descriptor.supportIndirectCommandBuffers;
    }
    return NO;
}

static constexpr NSUInteger kMaxMeshGrid = UINT16_MAX;

struct NVMTLMeshProgram {
    using Shader = std::unique_ptr<NVAirShaderResult, decltype(&nvair_result_destroy)>;
    Shader object {nullptr, nvair_result_destroy}, mesh {nullptr, nvair_result_destroy};
    MTLSize requiredObject {}, requiredMesh {};
    NSUInteger gridLimit = kMaxMeshGrid;

    bool prepare(NVMTLDevice *device,
                 MTLMeshRenderPipelineDescriptor *descriptor,
                 MTLPipelineOption options,
                 NSError **error) {
        const auto fail = [&](NSString *reason, NVAirStatus status = NVAIR_ERR_INVALID_ARG) {
            if (error)
                *error = [NSError errorWithDomain:@"NVMTLDriver"
                                             code:status
                                         userInfo:@ {NSLocalizedDescriptionKey : reason}];
            return false;
        };
        if (@available(macOS 26.0, *)) {
            requiredObject = descriptor.requiredThreadsPerObjectThreadgroup;
            requiredMesh = descriptor.requiredThreadsPerMeshThreadgroup;
            auto valid = [](MTLSize size, NSUInteger limit) {
                if (!size.width && !size.height && !size.depth)
                    return true;
                const uint32_t count = nvair_workgroup_threads(size.width, size.height, size.depth);
                return count && (!limit || count <= limit);
            };
            if (!valid(requiredObject, descriptor.maxTotalThreadsPerObjectThreadgroup) ||
                !valid(requiredMesh, descriptor.maxTotalThreadsPerMeshThreadgroup))
                return fail(@"Invalid required object or mesh threadgroup size");
        }
        NSArray *archives = nil;
        if (@available(macOS 15.0, *))
            archives = descriptor.binaryArchives;
        auto select = [&](bool task, Shader &shader) {
            NVMTLAirInput input;
            id<MTLFunction> fn = task ? descriptor.objectFunction : descriptor.meshFunction;
            MTLLinkedFunctions *linked = nil;
            if (@available(macOS 14.0, *))
                linked = task ? descriptor.objectLinkedFunctions : descriptor.meshLinkedFunctions;
            auto libraries = meshPreloaded(
                descriptor, sel_registerName(task ? "objectPreloadedLibraries" : "meshPreloadedLibraries"));
            input.opts.cache_dir = device.shaderCacheDir;
            input.opts.disable_hw_cbufs = meshIndirectCommands(descriptor);
            input.opts.has_object_shader = !task && descriptor.objectFunction;
            input.opts.max_total_threads_per_threadgroup = static_cast<uint16_t>(
                task ? descriptor.maxTotalThreadsPerObjectThreadgroup : descriptor.maxTotalThreadsPerMeshThreadgroup);
            const MTLSize required = task ? requiredObject : requiredMesh;
            input.opts.workgroup_size_override[0] = static_cast<uint16_t>(required.width);
            input.opts.workgroup_size_override[1] = static_cast<uint16_t>(required.height);
            input.opts.workgroup_size_override[2] = static_cast<uint16_t>(required.depth);
            if (!prepareAirInput(input, fn, linked, libraries, nullptr, error))
                return false;
            shader.reset(compileAirInput(device, fn, input, archives, options, nullptr, error));
            return shader && shader->stage == (task ? NVAIR_STAGE_OBJECT : NVAIR_STAGE_MESH);
        };
        if ((descriptor.objectFunction && !select(true, object)) || !select(false, mesh))
            return false;
        if (!object)
            return true;
        const NSUInteger named = object->reflection.entry.max_mesh_workgroups;
        const NSUInteger requested = descriptor.maxTotalThreadgroupsPerMeshGrid;
        if (named > kMaxMeshGrid || requested > kMaxMeshGrid || (named && requested && named != requested))
            return fail(@"Incompatible mesh grid limit");
        gridLimit = requested ? requested : (named ? named : kMaxMeshGrid);
        const NSUInteger declared = object->reflection.entry.payload_bytes;
        const NSUInteger length = descriptor.payloadMemoryLength;
        // A different payload extent can move the static shared addresses embedded in the object shader.
        if ((length && length != declared) ||
            (mesh->reflection.entry.payload_bytes && mesh->reflection.entry.payload_bytes > declared))
            return fail(@"Unsupported object and mesh payload lengths");
        return true;
    }
};

struct NVMTLRenderFunctionStage {
    NVAirStage stage = NVAIR_STAGE_UNKNOWN;
    MTLLinkedFunctions *linked = nil;
};

static id<MTLIntersectionFunctionTable> newIntersectionTable(NVMTLDevice *device,
                                                             id pipeline,
                                                             NVAirStage stage,
                                                             NSUInteger count) NS_RETURNS_RETAINED {
    if (stage == NVAIR_STAGE_UNKNOWN)
        return nil;
    auto *table = [[NVMTLVisibleFunctionTable alloc] initWithDevice:device
                                                      functionCount:count
                                                       functionType:MTLFunctionTypeIntersection
                                                           pipeline:pipeline
                                                              stage:stage];
    if (!table)
        return nil;
    return static_cast<id<MTLIntersectionFunctionTable>>(
        [[MTLIOAccelIntersectionFunctionTable alloc] initWithVisibleFunctionTable:table]);
}

static bool patchLayout(MTLRenderPipelineDescriptor *descriptor, NVAirStageInputLayout &layout) {
    if (descriptor.tessellationFactorFormat != MTLTessellationFactorFormatHalf ||
        descriptor.tessellationPartitionMode > MTLTessellationPartitionModeFractionalEven ||
        descriptor.tessellationOutputWindingOrder > MTLWindingCounterClockwise ||
        descriptor.tessellationFactorStepFunction > MTLTessellationFactorStepFunctionPerPatchAndPerInstance ||
        descriptor.tessellationControlPointIndexType > MTLTessellationControlPointIndexTypeUInt32 ||
        !descriptor.maxTessellationFactor ||
        descriptor.maxTessellationFactor > NVAIR_MAX_TESS_FACTOR)
        return false;
    layout.partition = static_cast<uint32_t>(descriptor.tessellationPartitionMode);
    layout.winding = static_cast<uint32_t>(descriptor.tessellationOutputWindingOrder);
    layout.factor_step = static_cast<uint32_t>(descriptor.tessellationFactorStepFunction);
    layout.factor_scale = descriptor.isTessellationFactorScaleEnabled;
    layout.max_factor = static_cast<uint32_t>(descriptor.maxTessellationFactor);
    if (descriptor.tessellationControlPointIndexType != MTLTessellationControlPointIndexTypeNone)
        layout.index_bytes = descriptor.tessellationControlPointIndexType == MTLTessellationControlPointIndexTypeUInt16
                                 ? sizeof(uint16_t)
                                 : sizeof(uint32_t);
    MTLVertexDescriptor *vd = descriptor.vertexDescriptor;
    for (unsigned i = 0; i < NVMTL_MAX_VERTEX_ATTRIBS; ++i) {
        MTLVertexAttributeDescriptor *ad = vd.attributes[i];
        if (!ad || ad.format == MTLVertexFormatInvalid)
            continue;
        if (ad.bufferIndex >= NVMTL_MAX_VERTEX_STREAMS || ad.offset > UINT32_MAX || ad.format > UINT32_MAX)
            return false;
        MTLVertexBufferLayoutDescriptor *ld = vd.layouts[ad.bufferIndex];
        const bool point = ld.stepFunction == MTLVertexStepFunctionPerPatchControlPoint;
        if ((!point &&
             ld.stepFunction != MTLVertexStepFunctionPerPatch &&
             ld.stepFunction != MTLVertexStepFunctionConstant) ||
            ld.stepRate > UINT32_MAX)
            return false;
        auto &attr = layout.attributes[i];
        attr.buffer = static_cast<uint32_t>(ad.bufferIndex);
        attr.format = static_cast<uint32_t>(ad.format);
        attr.offset = static_cast<uint32_t>(ad.offset);
        if (!layoutStride(ld.stride, ld.stepFunction == MTLVertexStepFunctionConstant, attr.stride))
            return false;
        attr.step_rate = static_cast<uint32_t>(ld.stepRate ? ld.stepRate : 1u);
        attr.step = point ? NVAIR_STEP_CONTROL_POINT : NVAIR_STEP_PATCH;
    }
    return true;
}

static NVAirShaderResult *compileVertex(NVMTLDevice *device,
                                        MTLRenderPipelineDescriptor *descriptor,
                                        MTLPipelineOption options,
                                        uint8_t *key,
                                        NSError **error,
                                        NVMTLTessellationHW *hw,
                                        BOOL disableHwCbufs) {
    id<MTLFunction> fn = descriptor.vertexFunction;
    const MTLPatchType domain = [fn respondsToSelector:@selector(patchType)] ? fn.patchType : MTLPatchTypeNone;
    const bool patch = domain != MTLPatchTypeNone;
    NVAirStageInputLayout layout {};
    if (patch && ((domain != MTLPatchTypeTriangle && domain != MTLPatchTypeQuad) || !patchLayout(descriptor, layout))) {
        if (error)
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_INVALID_ARG
                                     userInfo:@ {NSLocalizedDescriptionKey : @"Invalid tessellation descriptor"}];
        return nullptr;
    }
    NVAirShaderResult *vs = compileFunctionToAirEx(device,
                                                   fn,
                                                   descriptor.vertexLinkedFunctions,
                                                   descriptor.vertexPreloadedLibraries,
                                                   descriptor.binaryArchives,
                                                   options,
                                                   0u,
                                                   nullptr,
                                                   NO,
                                                   nullptr,
                                                   0u,
                                                   nullptr,
                                                   nullptr,
                                                   key,
                                                   error,
                                                   disableHwCbufs,
                                                   NO,
                                                   NO,
                                                   0,
                                                   patch ? &layout : nullptr);
    if (!vs)
        return nullptr;
    const auto &r = vs->reflection;
    if (patch != r.patch_enabled ||
        (patch && ((domain == MTLPatchTypeQuad) != r.patch_quad || fn.patchControlPointCount != r.patch_points))) {
        nvair_result_destroy(vs);
        if (error)
            *error =
                [NSError errorWithDomain:@"NVMTLDriver"
                                    code:NVAIR_ERR_INVALID_ARG
                                userInfo:@ {NSLocalizedDescriptionKey : @"Metal and AIR patch declarations disagree"}];
        return nullptr;
    }
    if (patch && hw) {
        hw->enabled = true;
        hw->points = r.patch_points;
        hw->quad = r.patch_quad;
        hw->index_bytes = static_cast<uint8_t>(layout.index_bytes);
        hw->max_factor = static_cast<uint8_t>(layout.max_factor);
        hw->counter_clockwise = layout.winding == MTLWindingCounterClockwise;
        hw->fractional_odd = layout.partition == MTLTessellationPartitionModeFractionalOdd;
        if (hw->fractional_odd && !(hw->max_factor & 1u))
            --hw->max_factor;
        hw->fractional_even = layout.partition == MTLTessellationPartitionModeFractionalEven;
        hw->power_of_two = layout.partition == MTLTessellationPartitionModePow2;
        hw->per_patch = layout.factor_step == MTLTessellationFactorStepFunctionPerPatch ||
                        layout.factor_step == MTLTessellationFactorStepFunctionPerPatchAndPerInstance;
        hw->per_instance = layout.factor_step == MTLTessellationFactorStepFunctionPerInstance ||
                           layout.factor_step == MTLTessellationFactorStepFunctionPerPatchAndPerInstance;
        hw->scale_enabled = layout.factor_scale;
    }
    return vs;
}

bool NVMTLVisitPipelineBuffers(id allocation, void(NS_NOESCAPE ^ visit)(NVMTLBuffer *)) {
    if ([allocation isKindOfClass:[NVMTLRenderPipelineState class]]) {
        auto *pipeline = static_cast<NVMTLRenderPipelineState *>(allocation);
        for (auto *state : {pipeline, [pipeline existingIcbNoHwCbufVariant]}) {
            if (!state)
                continue;
            for (NVMTLBuffer *buffer : {state.vertexShaderBuffer,
                                        state.fragmentShaderBuffer,
                                        state.patchVertexBuffer,
                                        state.patchControlBuffer,
                                        state.objectShaderBuffer,
                                        state.meshShaderBuffer,
                                        state.icbTemplateBacking}) {
                if (buffer)
                    visit(buffer);
            }
        }
        return true;
    }
    if ([allocation isKindOfClass:[NVMTLComputePipelineState class]]) {
        auto *pipeline = static_cast<NVMTLComputePipelineState *>(allocation);
        for (NVMTLBuffer *buffer : {pipeline.shaderBuffer, pipeline.icbShaderBuffer, pipeline.icbTemplateBacking}) {
            if (buffer)
                visit(buffer);
        }
        return true;
    }
    return false;
}

@implementation NVMTLRenderPipelineState {
    NVMTLDevice *_nvDevice;
    NVMTLRenderPipelineHW _hwPipeline;
    NVMTLBuffer *_vertexShaderBuffer;
    NVMTLBuffer *_fragmentShaderBuffer;
    NVMTLMeshBindings _meshBindings;
    NSUInteger _meshGridLimit;
    BOOL _meshDisableHwCbufs;
    MTLPipelineOption _archivePolicy;
    NSArray<id<MTLBinaryArchive>> *_meshArchives;
    id<MTLFunction> _objectFunction;
    id<MTLFunction> _meshFunction;
    MTLLinkedFunctions *_vertexLinkedFunctions;
    MTLLinkedFunctions *_fragmentLinkedFunctions;
    MTLLinkedFunctions *_objectLinkedFunctions;
    MTLLinkedFunctions *_meshLinkedFunctions;
    NSArray<id<MTLDynamicLibrary>> *_objectPreloadedLibraries;
    NSArray<id<MTLDynamicLibrary>> *_meshPreloadedLibraries;
    uint16_t _defaultObjWg[3];
    uint16_t _defaultMeshWg[3];
    uint16_t _objLimit;
    BOOL _objFixedWg;
    uint16_t _meshLimit;
    BOOL _meshFixedWg;
    BOOL _isMeshPipeline;
    BOOL _hasObjectShader;
    std::mutex _meshVariantLock;
    std::vector<std::unique_ptr<NVMTLMeshVariantEntry>> _meshVariants;
    uint32_t _vsInlineSamplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    uint32_t _fsInlineSamplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    uint32_t _objInlineSamplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    uint32_t _meshInlineSamplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    NVMTLStageHwCbufs _vsHwCbufs;
    NVMTLStageHwCbufs _fsHwCbufs;

    uint32_t _maxSlmBytesPerLane;
    uint32_t _maxCrsBytesPerWarp;
    uint64_t _icbTemplateGpuVa;
    MTLRenderPipelineDescriptor *_icbOrigDescriptor;
    std::mutex _icbNoHwCbufLock;
    NVMTLRenderPipelineState *_icbNoHwCbufVariant;
    MTLRenderPipelineReflection *_synthesizedReflection;
    uint64_t _reflectionUsageFlags;
}

- (NSUInteger)allocatedSize {
    return NVMTLAllocationSize(@[ self ]);
}
- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (const NVMTLRenderPipelineHW *)hwPipeline {
    return &_hwPipeline;
}
- (nullable NVMTLBuffer *)vertexShaderBuffer {
    return _vertexShaderBuffer;
}
- (nullable NVMTLBuffer *)fragmentShaderBuffer {
    return _fragmentShaderBuffer;
}
- (nullable NVMTLBuffer *)objectShaderBuffer {
    return _meshBindings.object.buffer;
}
- (nullable NVMTLBuffer *)meshShaderBuffer {
    return _meshBindings.mesh.buffer;
}
- (const uint32_t *)vsInlineSamplers {
    return _vsInlineSamplers;
}
- (const uint32_t *)fsInlineSamplers {
    return _fsInlineSamplers;
}
- (const uint32_t *)objInlineSamplers {
    return _objInlineSamplers;
}
- (const uint32_t *)meshInlineSamplers {
    return _meshInlineSamplers;
}
- (const NVMTLStageHwCbufs *)vsHwCbufs {
    return &_vsHwCbufs;
}
- (const NVMTLStageHwCbufs *)fsHwCbufs {
    return &_fsHwCbufs;
}
- (const NVMTLStageHwCbufs *)objHwCbufs {
    return &_meshBindings.object.cbufs;
}
- (const NVMTLStageHwCbufs *)meshHwCbufs {
    return &_meshBindings.mesh.cbufs;
}
- (BOOL)isMeshPipeline {
    return _isMeshPipeline;
}
- (BOOL)hasObjectShader {
    return _hasObjectShader;
}
- (uint32_t)maxSlmBytesPerLane {
    return _maxSlmBytesPerLane;
}
- (uint32_t)maxCrsBytesPerWarp {
    return _maxCrsBytesPerWarp;
}
- (uint64_t)icbTemplateGpuVa {
    return _icbTemplateGpuVa;
}
- (nullable MTLRenderPipelineReflection *)synthesizedReflection {
    return _synthesizedReflection;
}
- (uint64_t)reflectionUsageFlags {
    return _reflectionUsageFlags;
}
- (NVMTLRenderPipelineState *)icbNoHwCbufPipeline {
    if ((_vsHwCbufs.num_cbufs == 0u && _fsHwCbufs.num_cbufs == 0u) || !_icbOrigDescriptor) {
        return self;
    }
    std::lock_guard<std::mutex> lock(_icbNoHwCbufLock);
    if (!_icbNoHwCbufVariant) {
        _icbNoHwCbufVariant = [[NVMTLRenderPipelineState alloc] initWithDevice:_nvDevice
                                                                    descriptor:_icbOrigDescriptor
                                                                       options:_archivePolicy
                                                                disableHwCbufs:YES
                                                                         error:nil];
    }
    return _icbNoHwCbufVariant;
}
- (nullable NVMTLRenderPipelineState *)existingIcbNoHwCbufVariant {
    std::lock_guard<std::mutex> lock(_icbNoHwCbufLock);
    return _icbNoHwCbufVariant;
}
- (uint64_t)icbNoHwCbufTemplateGpuVa {
    return [self icbNoHwCbufPipeline].icbTemplateGpuVa;
}
- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_icbTemplateGpuVa};
    return rid;
}
- (uint64_t)uniqueIdentifier {
    return _icbTemplateGpuVa;
}
- (nullable id)newVertexShaderDebugInfo {
    return nil;
}
- (nullable id)newFragmentShaderDebugInfo {
    return nil;
}
- (NSUInteger)maxTotalThreadsPerObjectThreadgroup {
    return _objLimit ? _objLimit : NVAIR_MAX_WORKGROUP_THREADS;
}
- (NSUInteger)maxTotalThreadsPerMeshThreadgroup {
    return _meshLimit ? _meshLimit : NVAIR_MAX_WORKGROUP_THREADS;
}
- (NSUInteger)objectThreadExecutionWidth {
    return NVAIR_WARP_SIZE;
}
- (NSUInteger)meshThreadExecutionWidth {
    return NVAIR_WARP_SIZE;
}
- (NSUInteger)maxTotalThreadgroupsPerMeshGrid {
    return _meshGridLimit ? _meshGridLimit : kMaxMeshGrid;
}

- (MTLSize)defaultMeshGroup:(bool)object {
    const uint16_t *size = object ? _defaultObjWg : _defaultMeshWg;
    return MTLSizeMake(size[0], size[1], size[2]);
}

- (bool)matchesObjectThreads:(MTLSize)objectThreads meshThreads:(MTLSize)meshThreads {
    auto matches = [](MTLSize required, MTLSize actual) {
        return !required.width ||
               (required.width == actual.width && required.height == actual.height && required.depth == actual.depth);
    };
    return (!_hasObjectShader || matches(_requiredThreadsPerObjectThreadgroup, objectThreads)) &&
           matches(_requiredThreadsPerMeshThreadgroup, meshThreads);
}

- (const NVMTLRenderPipelineHW *_Nullable)hwPipelineForObjectThreads:(MTLSize)objThreads
                                                         meshThreads:(MTLSize)meshThreads
                                                            bindings:(const NVMTLMeshBindings **)bindings {
    return [self hwPipelineForObjectThreads:objThreads meshThreads:meshThreads partial:false bindings:bindings];
}

- (const NVMTLRenderPipelineHW *_Nullable)hwPipelineForObjectThreads:(MTLSize)objThreads
                                                         meshThreads:(MTLSize)meshThreads
                                                             partial:(bool)partial
                                                            bindings:(const NVMTLMeshBindings **)bindings {
    NVMTLMeshWgKey key {};
    if (!_isMeshPipeline ||
        (!partial && ![self matchesObjectThreads:objThreads meshThreads:meshThreads]) ||
        !meshWorkgroup(_hasObjectShader ? objThreads : MTLSize {}, _defaultObjWg, _objFixedWg, _objLimit, key.obj) ||
        !meshWorkgroup(meshThreads, _defaultMeshWg, _meshFixedWg, _meshLimit, key.mesh))
        return nullptr;

    key.partial = partial && _hasObjectShader;
    const bool changeObject = key.partial || memcmp(key.obj, _defaultObjWg, sizeof(key.obj)) != 0;
    const bool changeMesh = memcmp(key.mesh, _defaultMeshWg, sizeof(key.mesh)) != 0;
    if (!changeObject && !changeMesh) {
        *bindings = &_meshBindings;
        return &_hwPipeline;
    }

    std::lock_guard<std::mutex> lock(_meshVariantLock);
    for (const auto &v : _meshVariants) {
        if (v->key == key) {
            *bindings = &v->bindings;
            return &v->hw;
        }
    }

    auto entry = std::make_unique<NVMTLMeshVariantEntry>();
    entry->key = key;
    entry->hw = _hwPipeline;
    entry->bindings = _meshBindings;
    auto compile = [&](bool object) {
        return compileFunctionToAirEx(_nvDevice,
                                      object ? _objectFunction : _meshFunction,
                                      object ? _objectLinkedFunctions : _meshLinkedFunctions,
                                      object ? _objectPreloadedLibraries : _meshPreloadedLibraries,
                                      _meshArchives,
                                      _archivePolicy,
                                      object ? _objLimit : _meshLimit,
                                      object ? key.obj : key.mesh,
                                      !object && _hasObjectShader,
                                      nullptr,
                                      0u,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      nil,
                                      _meshDisableHwCbufs,
                                      object && key.partial);
    };
    if (changeObject && !uploadMeshStage(_nvDevice, compile(true), entry->hw.object_shader, entry->bindings.object))
        return nullptr;
    if (changeMesh && !uploadMeshStage(_nvDevice, compile(false), entry->hw.mesh_shader, entry->bindings.mesh))
        return nullptr;

    // Publish immutable bindings with the shader addresses only after both stages succeed.
    _meshVariants.push_back(std::move(entry));
    *bindings = &_meshVariants.back()->bindings;
    return &_meshVariants.back()->hw;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLRenderPipelineDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    return [self initWithDevice:device descriptor:descriptor options:MTLPipelineOptionNone error:error];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLRenderPipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                                  error:(NSError *_Nullable *_Nullable)error {
    return [self initWithDevice:device
                     descriptor:descriptor
                        options:options
                 disableHwCbufs:descriptor.supportIndirectCommandBuffers
                          error:error];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLRenderPipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                         disableHwCbufs:(BOOL)disableHwCbufs
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !descriptor) {
        return nil;
    }

    const NSUInteger samples = descriptor.rasterSampleCount;
    if (!validRenderStages(descriptor, error) || !validRasterSampleCount(device, samples, error))
        return nil;
    self = [super initWithDevice:device pipelineStateDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    memset(&_hwPipeline, 0, sizeof(_hwPipeline));
    if (!renderTargetFormats(device.hwInfo, descriptor, _hwPipeline.formats, error))
        return nil;
    memset(_vsInlineSamplers, 0, sizeof(_vsInlineSamplers));
    memset(_fsInlineSamplers, 0, sizeof(_fsInlineSamplers));
    memset(_objInlineSamplers, 0, sizeof(_objInlineSamplers));
    memset(_meshInlineSamplers, 0, sizeof(_meshInlineSamplers));
    _maxSlmBytesPerLane = 0u;
    _maxCrsBytesPerWarp = 0u;
    _isMeshPipeline = NO;
    _hasObjectShader = NO;

    NSArray<id<MTLBinaryArchive>> *archives = descriptor.binaryArchives;
    const BOOL wantReflection = ((options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo)) != 0);
    NSArray *vertexArgs = nil;
    NSArray *fragmentArgs = nil;
    std::vector<NVAirStageIO> vsOutputs;
    if (descriptor.vertexFunction) {
        _vertexLinkedFunctions = [descriptor.vertexLinkedFunctions copy];
        auto &tess = _hwPipeline.tessellation;
        NVAirShaderResult *vs = compileVertex(device, descriptor, options, nullptr, error, &tess, disableHwCbufs);
        if (!vs) {
            return nil;
        }
        copyReflectionHwCbufs(vs->reflection, &_vsHwCbufs, tess.enabled ? nil : descriptor.vertexDescriptor);
        if (wantReflection)
            vertexArgs = buildArgumentsFromAirReflection(device, &vs->reflection);
        for (uint32_t i = 0u; i < vs->reflection.num_stage_ios; ++i) {
            if (vs->reflection.stage_ios[i].is_output) {
                vsOutputs.push_back(vs->reflection.stage_ios[i]);
            }
        }
        uint32_t vsInlineCount = vs->reflection.num_inline_samplers;
        if (vsInlineCount > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
            vsInlineCount = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
        }
        for (uint32_t i = 0u; i < vsInlineCount; ++i) {
            _vsInlineSamplers[i] = [device allocateInlineSamplerHandle:&vs->reflection.inline_samplers[i]];
        }
        if (vs->slm_size > _maxSlmBytesPerLane)
            _maxSlmBytesPerLane = vs->slm_size;
        if (vs->crs_size > _maxCrsBytesPerWarp)
            _maxCrsBytesPerWarp = vs->crs_size;
        if (vs->slm_size > 0u) {
            _reflectionUsageFlags |= kNVMTLRenderUsageVertRegSpill;
        }
        if (vs->writes_point_size) {
            _reflectionUsageFlags |= kNVMTLRenderUsageVertWritesPointSize;
        }

        const bool vsWritesLayer = vs->writes_layer;
        const bool vsWritesPsize = vs->writes_point_size;
        const uint8_t vsClipEnable = vs->clip_enable;
        const uint8_t vsCullEnable = vs->cull_enable;
        NVMTLShaderCodeSlice slice = [device uploadShaderResult:vs includeSph:YES error:error];
        nvair_result_destroy(vs);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.vertex_shader.enabled = true;
        _hwPipeline.vertex_shader.writes_layer = vsWritesLayer;
        _hwPipeline.vertex_shader.writes_point_size = vsWritesPsize;
        _hwPipeline.vertex_shader.clip_enable = vsClipEnable;
        _hwPipeline.vertex_shader.cull_enable = vsCullEnable;
        _hwPipeline.vertex_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.vertex_shader.rodata_gpu_va = slice.rodataGpuVa;
        _hwPipeline.vertex_shader.total_size = slice.totalSize;
        _hwPipeline.vertex_shader.num_gprs = slice.numGprs;
        _vertexShaderBuffer = slice.backingBuffer;
        if (tess.enabled) {
            auto bind = [&](NVAirBuiltinShader kind, NVMTLShaderBindHW &shader) -> NVMTLBuffer * {
                const auto code = [device builtinShaderSlice:kind error:error];
                if (!code.valid)
                    return nil;
                shader.enabled = true;
                shader.hdr_gpu_va = code.gpuVa;
                shader.total_size = code.totalSize;
                shader.num_gprs = code.numGprs;
                return code.backingBuffer;
            };
            _patchVertexBuffer = bind(NVAIR_BUILTIN_PATCH_VS, tess.vertex);
            if (!_patchVertexBuffer)
                return nil;
            _patchControlBuffer = bind(tess.quad ? NVAIR_BUILTIN_QUAD_TCS : NVAIR_BUILTIN_TRIANGLE_TCS, tess.control);
            if (!_patchControlBuffer)
                return nil;
        }
    }

    if (descriptor.fragmentFunction) {
        _fragmentLinkedFunctions = [descriptor.fragmentLinkedFunctions copy];
        NSArray<id<MTLDynamicLibrary>> *fPreloaded = descriptor.fragmentPreloadedLibraries;
        NVAirShaderResult *fs = compileFunctionToAirEx(device,
                                                       descriptor.fragmentFunction,
                                                       _fragmentLinkedFunctions,
                                                       fPreloaded,
                                                       archives,
                                                       options,
                                                       0u,
                                                       nullptr,
                                                       NO,
                                                       vsOutputs.empty() ? nullptr : vsOutputs.data(),
                                                       static_cast<uint32_t>(vsOutputs.size()),
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       error,
                                                       disableHwCbufs);
        if (!fs) {
            return nil;
        }
        copyReflectionHwCbufs(fs->reflection, &_fsHwCbufs);
        if (wantReflection)
            fragmentArgs = buildArgumentsFromAirReflection(device, &fs->reflection);
        _hwPipeline.stencil_reference = fs->reflection.stencil_reference;
        _hwPipeline.fragment_shader.reads_interlock_ticket =
            NVVAL_MW_GET(fs->sph, NVC797, SPHV4T2, READS_INTERLOCK_TICKET);
        const bool fsWritesDepth = fs->writes_depth;
        const bool fsZMinBounded = fs->z_min_bounded;
        const bool fsZMaxBounded = fs->z_max_bounded;
        const bool fsEarlyZ = fs->early_fragment_tests;
        const bool fsUsesSampleShading = fs->uses_sample_shading;
        uint32_t fsInlineCount = fs->reflection.num_inline_samplers;
        if (fsInlineCount > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
            fsInlineCount = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
        }
        for (uint32_t i = 0u; i < fsInlineCount; ++i) {
            _fsInlineSamplers[i] = [device allocateInlineSamplerHandle:&fs->reflection.inline_samplers[i]];
        }
        if (fs->slm_size > _maxSlmBytesPerLane)
            _maxSlmBytesPerLane = fs->slm_size;
        if (fs->crs_size > _maxCrsBytesPerWarp)
            _maxCrsBytesPerWarp = fs->crs_size;
        if (fsWritesDepth) {
            _reflectionUsageFlags |= kNVMTLRenderUsageFragWritesDepth;
        }
        if (fs->slm_size > 0u) {
            _reflectionUsageFlags |= kNVMTLRenderUsageFragRegSpill;
        }

        NVMTLShaderCodeSlice slice = [device uploadShaderResult:fs includeSph:YES error:error];
        nvair_result_destroy(fs);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.fragment_shader.enabled = true;
        _hwPipeline.fragment_shader.writes_depth = fsWritesDepth;
        _hwPipeline.fragment_shader.z_min_bounded = fsZMinBounded;
        _hwPipeline.fragment_shader.z_max_bounded = fsZMaxBounded;
        _hwPipeline.fragment_shader.early_fragment_tests = fsEarlyZ;
        _hwPipeline.fragment_shader.uses_sample_shading = fsUsesSampleShading;
        _hwPipeline.fragment_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.fragment_shader.rodata_gpu_va = slice.rodataGpuVa;
        _hwPipeline.fragment_shader.total_size = slice.totalSize;
        _hwPipeline.fragment_shader.num_gprs = slice.numGprs;
        _fragmentShaderBuffer = slice.backingBuffer;
    }

    if (vertexArgs || fragmentArgs) {
        _synthesizedReflection =
            [[NVMTLRenderPipelineReflectionImpl alloc] initWithVertexArguments:vertexArgs ?: @[]
                                                             fragmentArguments:fragmentArgs ?: @[]
                                                               objectArguments:nil
                                                                 meshArguments:nil
                                                                    usageFlags:_reflectionUsageFlags];
    }

    _hwPipeline.rasterization_enabled = descriptor.rasterizationEnabled ? true : false;
    _hwPipeline.alpha_to_coverage = descriptor.alphaToCoverageEnabled ? true : false;
    _hwPipeline.alpha_to_one = descriptor.alphaToOneEnabled ? true : false;
    {
        SEL glModeSel = sel_registerName("openGLModeEnabled");
        if ([descriptor respondsToSelector:glModeSel]) {
            _hwPipeline.opengl_mode =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, glModeSel) ? true : false;
        }
        SEL logicEnSel = sel_registerName("isLogicOperationEnabled");
        if ([descriptor respondsToSelector:logicEnSel]) {
            _hwPipeline.logic_op_enable =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, logicEnSel) ? true : false;
        }
        SEL logicOpSel = sel_registerName("logicOperation");
        if (_hwPipeline.logic_op_enable && [descriptor respondsToSelector:logicOpSel]) {
            _hwPipeline.logic_op = static_cast<uint8_t>(
                reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, logicOpSel) & NVMTL_LOGIC_OP_MASK);
        }
        SEL psizeVsSel = sel_registerName("isPointSizeOutputVS");
        if (_hwPipeline.opengl_mode) {
            _hwPipeline.point_size_output_vs = _hwPipeline.vertex_shader.writes_point_size;
        } else if ([descriptor respondsToSelector:psizeVsSel]) {
            _hwPipeline.point_size_output_vs =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, psizeVsSel) ? true : false;
        }
        SEL pcoordLlSel = sel_registerName("isPointCoordLowerLeft");
        if ([descriptor respondsToSelector:pcoordLlSel]) {
            _hwPipeline.point_coord_lower_left =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, pcoordLlSel) ? true : false;
        }
        SEL dsWriteDisSel = sel_registerName("isDepthStencilWriteDisabled");
        if ([descriptor respondsToSelector:dsWriteDisSel]) {
            _hwPipeline.depth_stencil_write_disabled =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, dsWriteDisSel) ? true : false;
        }
    }
    _hwPipeline.sample_count = static_cast<uint32_t>(samples);
    if (_hwPipeline.opengl_mode &&
        _hwPipeline.sample_count > 1u &&
        _hwPipeline.sample_count <= sizeof(_hwPipeline.disabled_samples) * CHAR_BIT) {
        const uint32_t n = _hwPipeline.sample_count;
        const uint32_t full = (1u << n) - 1u;
        uint32_t mask = full;
        SEL sampleMask = sel_registerName("sampleMask");
        if ([descriptor respondsToSelector:sampleMask])
            mask &= reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, sampleMask);
        SEL coverage = sel_registerName("sampleCoverage");
        SEL invert = sel_registerName("sampleCoverageInvert");
        if ([descriptor respondsToSelector:coverage] && [descriptor respondsToSelector:invert]) {
            const float value = reinterpret_cast<float (*)(id, SEL)>(objc_msgSend)(descriptor, coverage);
            // The renderer also sends 1.0 with a stale invert bit when coverage is disabled.
            if (value >= 0.0f && value < 1.0f) {
                const uint32_t covered = (1u << static_cast<uint32_t>(value * n + 0.5f)) - 1u;
                mask &= reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, invert) ? ~covered : covered;
            }
        }
        _hwPipeline.disabled_samples = static_cast<uint16_t>(full & ~mask);
    }

    uint32_t colorCount = 0u;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor *att = descriptor.colorAttachments[i];
        if (!att) {
            continue;
        }
        if (att.pixelFormat != MTLPixelFormatInvalid) {
            colorCount = i + 1u;
        }
        NVMTLBlendAttachmentHW *dst = &_hwPipeline.blend[i];
        dst->blend_enable = att.blendingEnabled ? true : false;
        dst->rgb_op = toHwBlendOp(att.rgbBlendOperation);
        dst->alpha_op = toHwBlendOp(att.alphaBlendOperation);
        dst->src_rgb = toHwBlendFactor(att.sourceRGBBlendFactor);
        dst->dst_rgb = toHwBlendFactor(att.destinationRGBBlendFactor);
        dst->src_alpha = toHwBlendFactor(att.sourceAlphaBlendFactor);
        dst->dst_alpha = toHwBlendFactor(att.destinationAlphaBlendFactor);

        dst->write_mask = colorWriteMask(att.writeMask);
    }
    _hwPipeline.color_count = colorCount ? colorCount : 1u;

    MTLVertexDescriptor *vd = descriptor.vertexDescriptor;
    if (vd && !_hwPipeline.tessellation.enabled) {
        uint32_t maxAttr = 0u;
        for (uint32_t i = 0u; i < NVMTL_MAX_VERTEX_ATTRIBS; ++i) {
            MTLVertexAttributeDescriptor *ad = vd.attributes[i];
            if (ad && ad.format != MTLVertexFormatInvalid) {
                _hwPipeline.vertex_attribs[i].enabled = true;
                _hwPipeline.vertex_attribs[i].buffer_index = static_cast<uint32_t>(ad.bufferIndex);
                _hwPipeline.vertex_attribs[i].offset = static_cast<uint32_t>(ad.offset);
                _hwPipeline.vertex_attribs[i].mtl_vertex_format = static_cast<uint32_t>(ad.format);
                maxAttr = i + 1u;
            }
        }
        _hwPipeline.num_vertex_attribs = maxAttr;

        for (uint32_t b = 0u; b < NVMTL_MAX_VERTEX_STREAMS; ++b) {
            MTLVertexBufferLayoutDescriptor *ld = vd.layouts[b];
            if (ld && ld.stride > 0u) {
                _hwPipeline.vertex_streams[b].enabled = true;
                if (!layoutStride(ld.stride,
                                  ld.stepFunction == MTLVertexStepFunctionConstant,
                                  _hwPipeline.vertex_streams[b].stride)) {
                    if (error)
                        *error =
                            [NSError errorWithDomain:@"NVMTLDriver"
                                                code:NVAIR_ERR_INVALID_ARG
                                            userInfo:@{NSLocalizedDescriptionKey : @"Invalid vertex buffer stride"}];
                    return nil;
                }
                _hwPipeline.vertex_streams[b].per_instance = (ld.stepFunction == MTLVertexStepFunctionPerInstance);
                _hwPipeline.vertex_streams[b].divisor = static_cast<uint32_t>(ld.stepRate ? ld.stepRate : 1u);
            }
        }
    }

    bool requiresTemplate = disableHwCbufs;
    NVMTLGpuSlabAlloc tmpl = [device allocIcbTemplateForRender:YES backing:nullptr];
    static_assert(sizeof(NVAirIcbRenderTemplate) == NV_ICB_RENDER_TMPL_BYTES);
    if (tmpl.valid && tmpl.cpuPtr && tmpl.gpuVa && tmpl.size >= sizeof(NVAirIcbRenderTemplate)) {
        auto *t = static_cast<NVAirIcbRenderTemplate *>(tmpl.cpuPtr);
        *t = NVAirIcbRenderTemplate {};
        NVMTLPushBuf tmpPb {};
        nvmtl_push_init(&tmpPb, t->words, NV_ICB_RENDER_TMPL_MAX_DWORDS, tmpl.gpuVa + NV_ICB_RENDER_TMPL_DWORDS_OFF);
        if (nvmtl_emit_render_template(device.hwInfo, &tmpPb, &_hwPipeline)) {
            for (uint32_t b = 0; b < NVMTL_MAX_VERTEX_STREAMS; ++b) {
                if (_hwPipeline.vertex_streams[b].enabled) {
                    t->stream_mask |= 1u << b;
                    t->strides[b] = _hwPipeline.vertex_streams[b].stride;
                }
            }
            const auto &tess = _hwPipeline.tessellation;
            if (tess.enabled) {
                t->patch_enabled = 1;
                t->patch.points = tess.points;
                t->patch.index_bytes = tess.index_bytes;
                t->patch.factor_bytes =
                    tess.quad ? sizeof(MTLQuadTessellationFactorsHalf) : sizeof(MTLTriangleTessellationFactorsHalf);
                t->patch.patch_stride = tess.per_patch ? t->patch.factor_bytes : 0;
                t->patch.per_instance = tess.per_instance;
                t->patch.scale_enabled = tess.scale_enabled;
                t->patch.max_factor = tess.max_factor;
                t->patch.power_of_two = tess.power_of_two;
            }
            t->sample_count = _hwPipeline.sample_count;
            t->formats = _hwPipeline.formats;
            t->vs_rodata = _hwPipeline.vertex_shader.rodata_gpu_va;
            t->fs_rodata = _hwPipeline.fragment_shader.rodata_gpu_va;
            memcpy(t->vs_inline, _vsInlineSamplers, sizeof(t->vs_inline));
            memcpy(t->fs_inline, _fsInlineSamplers, sizeof(t->fs_inline));
            nvmtlSampleMasks(t->sample_masks,
                             _hwPipeline.fragment_shader.uses_sample_shading && _hwPipeline.sample_count > 1u);
            t->count = static_cast<uint32_t>(nvmtl_push_dwords(&tmpPb));
            __builtin_ia32_sfence();
            std::atomic_thread_fence(std::memory_order_release);
            NVMTLRenderTemplateRecord record {tmpl.gpuVa, _maxSlmBytesPerLane, _maxCrsBytesPerWarp};
            requiresTemplate = true;
            _icbTemplateBacking = [device publishRenderTemplate:record
                                               explicitPipeline:descriptor.supportIndirectCommandBuffers ? self : nil];
            if (_icbTemplateBacking)
                _icbTemplateGpuVa = tmpl.gpuVa;
        }
    }
    if (requiresTemplate && !_icbTemplateGpuVa) {
        if (error)
            *error =
                [NSError errorWithDomain:@"NVMTLDriver"
                                    code:NVAIR_ERR_OUT_OF_MEMORY
                                userInfo:@{NSLocalizedDescriptionKey : @"Unable to encode indirect render pipeline"}];
        return nil;
    }
    if (!disableHwCbufs && (_vsHwCbufs.num_cbufs > 0u || _fsHwCbufs.num_cbufs > 0u)) {
        _icbOrigDescriptor = [descriptor copy];
        _archivePolicy = options & MTLPipelineOptionFailOnBinaryArchiveMiss;
    }

    return self;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                         meshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    return [self initWithDevice:device meshDescriptor:descriptor options:MTLPipelineOptionNone error:error];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                         meshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !descriptor || !descriptor.meshFunction) {
        if (error) {
            *error = [NSError
                errorWithDomain:@"NVMTLDriver"
                           code:NVAIR_ERR_INVALID_ARG
                       userInfo:@{
                           NSLocalizedDescriptionKey : @"Mesh render pipeline descriptor requires a meshFunction"
                       }];
        }
        return nil;
    }

    SEL meshInitSel = @selector(initWithDevice:
             meshRenderPipelineStateDescriptor:objectThreadExecutionWidth:meshThreadExecutionWidth
                                              :maxTotalThreadgroupsPerMeshGrid:);
    if (![_MTLRenderPipelineState instancesRespondToSelector:meshInitSel]) {
        if (error) {
            *error = [NSError
                errorWithDomain:@"NVMTLDriver"
                           code:NVAIR_ERR_UNSUPPORTED_IR
                       userInfo:@{NSLocalizedDescriptionKey : @"Mesh render pipeline base initializer unavailable"}];
        }
        return nil;
    }

    const NSUInteger samples = descriptor.rasterSampleCount;
    if (!validRenderStages(descriptor, error) || !validRasterSampleCount(device, samples, error))
        return nil;
    NVMTLMeshProgram program;
    if (!program.prepare(device, descriptor, options, error))
        return nil;
    self = [super initWithDevice:device
        meshRenderPipelineStateDescriptor:descriptor
               objectThreadExecutionWidth:NVAIR_WARP_SIZE
                 meshThreadExecutionWidth:NVAIR_WARP_SIZE
          maxTotalThreadgroupsPerMeshGrid:program.gridLimit];
    if (!self) {
        return nil;
    }

    _meshGridLimit = program.gridLimit;
    _requiredThreadsPerObjectThreadgroup = program.requiredObject;
    _requiredThreadsPerMeshThreadgroup = program.requiredMesh;
    _nvDevice = device;
    memset(&_hwPipeline, 0, sizeof(_hwPipeline));
    if (!renderTargetFormats(device.hwInfo, descriptor, _hwPipeline.formats, error))
        return nil;
    memset(_vsInlineSamplers, 0, sizeof(_vsInlineSamplers));
    memset(_fsInlineSamplers, 0, sizeof(_fsInlineSamplers));
    memset(_objInlineSamplers, 0, sizeof(_objInlineSamplers));
    memset(_meshInlineSamplers, 0, sizeof(_meshInlineSamplers));
    _maxSlmBytesPerLane = 0u;
    _maxCrsBytesPerWarp = 0u;
    _isMeshPipeline = YES;
    _hasObjectShader = (descriptor.objectFunction != nil);
    _objectFunction = descriptor.objectFunction;
    _meshFunction = descriptor.meshFunction;
    if (@available(macOS 14.0, *)) {
        _objectLinkedFunctions = [descriptor.objectLinkedFunctions copy];
        _meshLinkedFunctions = [descriptor.meshLinkedFunctions copy];
    }
    _objectPreloadedLibraries = meshPreloaded(descriptor, sel_registerName("objectPreloadedLibraries"));
    _meshPreloadedLibraries = meshPreloaded(descriptor, sel_registerName("meshPreloadedLibraries"));
    _defaultObjWg[0] = NVAIR_WARP_SIZE;
    _defaultObjWg[1] = 1u;
    _defaultObjWg[2] = 1u;

    _archivePolicy = options & MTLPipelineOptionFailOnBinaryArchiveMiss;
    if (@available(macOS 15.0, *)) {
        _meshArchives = [descriptor.binaryArchives copy];
    }
    const BOOL disableHwCbufs = meshIndirectCommands(descriptor);
    _meshDisableHwCbufs = disableHwCbufs;
    const bool wantReflection = options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo);
    NSArray *objectArgs = nil, *meshArgs = nil, *fragmentArgs = nil;
    if (descriptor.objectFunction) {
        auto *os = program.object.release();
        if (wantReflection)
            objectArgs = buildArgumentsFromAirReflection(device, &os->reflection);
        _objectThreadgroupMask = os->reflection.object_storage.mask;
        _objLimit = os->reflection.max_threads_per_threadgroup;
        _objFixedWg = os->reflection.has_fixed_workgroup_size ? YES : NO;
        memcpy(_defaultObjWg, os->reflection.entry.group.size, sizeof(_defaultObjWg));
        uint32_t objInlineCount = os->reflection.num_inline_samplers;
        if (objInlineCount > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
            objInlineCount = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
        }
        for (uint32_t i = 0u; i < objInlineCount; ++i) {
            _objInlineSamplers[i] = [device allocateInlineSamplerHandle:&os->reflection.inline_samplers[i]];
        }
        if (os->slm_size > _maxSlmBytesPerLane)
            _maxSlmBytesPerLane = os->slm_size;
        if (os->crs_size > _maxCrsBytesPerWarp)
            _maxCrsBytesPerWarp = os->crs_size;

        if (!uploadMeshStage(device, os, _hwPipeline.object_shader, _meshBindings.object, error))
            return nil;
    }

    std::vector<NVAirStageIO> meshOutputs;
    uint32_t meshPrimOmap[4] {};
    {
        auto *ms = program.mesh.release();
        if (wantReflection)
            meshArgs = buildArgumentsFromAirReflection(device, &ms->reflection);
        _meshLimit = ms->reflection.max_threads_per_threadgroup;
        _meshFixedWg = ms->reflection.has_fixed_workgroup_size ? YES : NO;
        memcpy(_defaultMeshWg, ms->reflection.entry.group.size, sizeof(_defaultMeshWg));
        for (uint32_t i = 0u; i < ms->reflection.num_stage_ios; ++i) {
            if (ms->reflection.stage_ios[i].is_output) {
                meshOutputs.push_back(ms->reflection.stage_ios[i]);
            }
        }
        if (ms->has_gs_sph) {
            for (uint32_t w = 0u; w < 4u; ++w) {
                meshPrimOmap[w] = (ms->gs_sph[13u + w] >> 16) | (ms->gs_sph[14u + w] << 16);
            }
        }
        uint32_t meshInlineCount = ms->reflection.num_inline_samplers;
        if (meshInlineCount > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
            meshInlineCount = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
        }
        for (uint32_t i = 0u; i < meshInlineCount; ++i) {
            _meshInlineSamplers[i] = [device allocateInlineSamplerHandle:&ms->reflection.inline_samplers[i]];
        }
        if (ms->slm_size > _maxSlmBytesPerLane)
            _maxSlmBytesPerLane = ms->slm_size;
        if (ms->crs_size > _maxCrsBytesPerWarp)
            _maxCrsBytesPerWarp = ms->crs_size;
        if (ms->slm_size > 0u) {
            _reflectionUsageFlags |= kNVMTLRenderUsageVertRegSpill;
        }
        if (ms->writes_point_size) {
            _reflectionUsageFlags |= kNVMTLRenderUsageVertWritesPointSize;
        }

        if (!uploadMeshStage(device, ms, _hwPipeline.mesh_shader, _meshBindings.mesh, error))
            return nil;
    }

    if (descriptor.fragmentFunction) {
        if (@available(macOS 14.0, *))
            _fragmentLinkedFunctions = [descriptor.fragmentLinkedFunctions copy];
        NSArray<id<MTLDynamicLibrary>> *fPreloaded =
            meshPreloaded(descriptor, sel_registerName("fragmentPreloadedLibraries"));
        NVAirShaderResult *fs = compileFunctionToAirEx(device,
                                                       descriptor.fragmentFunction,
                                                       _fragmentLinkedFunctions,
                                                       fPreloaded,
                                                       _meshArchives,
                                                       options,
                                                       0u,
                                                       nullptr,
                                                       NO,
                                                       meshOutputs.empty() ? nullptr : meshOutputs.data(),
                                                       static_cast<uint32_t>(meshOutputs.size()),
                                                       _hwPipeline.mesh_shader.has_gs_sph ? meshPrimOmap : nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       error,
                                                       disableHwCbufs);
        if (!fs) {
            return nil;
        }
        if (wantReflection)
            fragmentArgs = buildArgumentsFromAirReflection(device, &fs->reflection);
        copyReflectionHwCbufs(fs->reflection, &_fsHwCbufs);
        _hwPipeline.stencil_reference = fs->reflection.stencil_reference;
        _hwPipeline.fragment_shader.reads_interlock_ticket =
            NVVAL_MW_GET(fs->sph, NVC797, SPHV4T2, READS_INTERLOCK_TICKET);
        const bool fsWritesDepth = fs->writes_depth;
        const bool fsZMinBounded = fs->z_min_bounded;
        const bool fsZMaxBounded = fs->z_max_bounded;
        const bool fsEarlyZ = fs->early_fragment_tests;
        const bool fsUsesSampleShading = fs->uses_sample_shading;
        uint32_t fsInlineCount = fs->reflection.num_inline_samplers;
        if (fsInlineCount > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS) {
            fsInlineCount = NV_ROOT_CBUF_MAX_INLINE_SAMPLERS;
        }
        for (uint32_t i = 0u; i < fsInlineCount; ++i) {
            _fsInlineSamplers[i] = [device allocateInlineSamplerHandle:&fs->reflection.inline_samplers[i]];
        }
        if (fs->slm_size > _maxSlmBytesPerLane)
            _maxSlmBytesPerLane = fs->slm_size;
        if (fs->crs_size > _maxCrsBytesPerWarp)
            _maxCrsBytesPerWarp = fs->crs_size;
        if (fsWritesDepth) {
            _reflectionUsageFlags |= kNVMTLRenderUsageFragWritesDepth;
        }
        if (fs->slm_size > 0u) {
            _reflectionUsageFlags |= kNVMTLRenderUsageFragRegSpill;
        }

        NVMTLShaderCodeSlice slice = [device uploadShaderResult:fs includeSph:YES error:error];
        nvair_result_destroy(fs);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.fragment_shader.enabled = true;
        _hwPipeline.fragment_shader.writes_depth = fsWritesDepth;
        _hwPipeline.fragment_shader.z_min_bounded = fsZMinBounded;
        _hwPipeline.fragment_shader.z_max_bounded = fsZMaxBounded;
        _hwPipeline.fragment_shader.early_fragment_tests = fsEarlyZ;
        _hwPipeline.fragment_shader.uses_sample_shading = fsUsesSampleShading;
        _hwPipeline.fragment_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.fragment_shader.rodata_gpu_va = slice.rodataGpuVa;
        _hwPipeline.fragment_shader.total_size = slice.totalSize;
        _hwPipeline.fragment_shader.num_gprs = slice.numGprs;
        _fragmentShaderBuffer = slice.backingBuffer;
    }

    if (wantReflection) {
        _synthesizedReflection =
            [[NVMTLRenderPipelineReflectionImpl alloc] initWithVertexArguments:nil
                                                             fragmentArguments:fragmentArgs
                                                               objectArguments:objectArgs
                                                                 meshArguments:meshArgs
                                                                    usageFlags:_reflectionUsageFlags];
    }
    _hwPipeline.rasterization_enabled = descriptor.rasterizationEnabled ? true : false;
    _hwPipeline.alpha_to_coverage = descriptor.alphaToCoverageEnabled ? true : false;
    _hwPipeline.alpha_to_one = descriptor.alphaToOneEnabled ? true : false;
    {
        SEL glModeSel = sel_registerName("openGLModeEnabled");
        if ([descriptor respondsToSelector:glModeSel]) {
            _hwPipeline.opengl_mode =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, glModeSel) ? true : false;
        }
        SEL logicEnSel = sel_registerName("isLogicOperationEnabled");
        if ([descriptor respondsToSelector:logicEnSel]) {
            _hwPipeline.logic_op_enable =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, logicEnSel) ? true : false;
        }
        SEL logicOpSel = sel_registerName("logicOperation");
        if (_hwPipeline.logic_op_enable && [descriptor respondsToSelector:logicOpSel]) {
            _hwPipeline.logic_op = static_cast<uint8_t>(
                reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, logicOpSel) & NVMTL_LOGIC_OP_MASK);
        }
        SEL psizeVsSel = sel_registerName("isPointSizeOutputVS");
        if ([descriptor respondsToSelector:psizeVsSel]) {
            _hwPipeline.point_size_output_vs =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, psizeVsSel) ? true : false;
        }
        SEL pcoordLlSel = sel_registerName("isPointCoordLowerLeft");
        if ([descriptor respondsToSelector:pcoordLlSel]) {
            _hwPipeline.point_coord_lower_left =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, pcoordLlSel) ? true : false;
        }
        SEL dsWriteDisSel = sel_registerName("isDepthStencilWriteDisabled");
        if ([descriptor respondsToSelector:dsWriteDisSel]) {
            _hwPipeline.depth_stencil_write_disabled =
                reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, dsWriteDisSel) ? true : false;
        }
    }
    _hwPipeline.sample_count = static_cast<uint32_t>(samples);

    uint32_t colorCount = 0u;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor *att = descriptor.colorAttachments[i];
        if (!att) {
            continue;
        }
        if (att.pixelFormat != MTLPixelFormatInvalid) {
            colorCount = i + 1u;
        }
        NVMTLBlendAttachmentHW *dst = &_hwPipeline.blend[i];
        dst->blend_enable = att.blendingEnabled ? true : false;
        dst->rgb_op = toHwBlendOp(att.rgbBlendOperation);
        dst->alpha_op = toHwBlendOp(att.alphaBlendOperation);
        dst->src_rgb = toHwBlendFactor(att.sourceRGBBlendFactor);
        dst->dst_rgb = toHwBlendFactor(att.destinationRGBBlendFactor);
        dst->src_alpha = toHwBlendFactor(att.sourceAlphaBlendFactor);
        dst->dst_alpha = toHwBlendFactor(att.destinationAlphaBlendFactor);

        dst->write_mask = colorWriteMask(att.writeMask);
    }
    _hwPipeline.color_count = colorCount ? colorCount : 1u;

    return self;
}

- (NVMTLRenderFunctionStage)visibleFunctionStage:(MTLRenderStages)stage {
    switch (stage) {
    case MTLRenderStageVertex:
        if (_hwPipeline.vertex_shader.enabled)
            return {NVAIR_STAGE_VERTEX, _vertexLinkedFunctions};
        break;
    case MTLRenderStageFragment:
        if (_hwPipeline.fragment_shader.enabled)
            return {NVAIR_STAGE_FRAGMENT, _fragmentLinkedFunctions};
        break;
    case MTLRenderStageObject:
        if (_hwPipeline.object_shader.enabled)
            return {NVAIR_STAGE_OBJECT, _objectLinkedFunctions};
        break;
    case MTLRenderStageMesh:
        if (_hwPipeline.mesh_shader.enabled)
            return {NVAIR_STAGE_MESH, _meshLinkedFunctions};
        break;
    default:
        break;
    }
    return {};
}

- (nullable id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function stage:(MTLRenderStages)stage {
    const auto target = [self visibleFunctionStage:stage];
    const uint64_t fid = linkedFunctionId(_nvDevice, target.linked, function);
    if (!fid)
        return nil;
    return static_cast<id<MTLFunctionHandle>>([[NVMTLFunctionHandle alloc] initWithName:function.name
                                                                           functionType:function.functionType
                                                                                 device:_nvDevice
                                                                               pipeline:self
                                                                                  stage:target.stage
                                                                             functionId:fid]);
}

- (nullable id<MTLFunctionHandle>)functionHandleWithName:(NSString *)name stage:(MTLRenderStages)stage {
    if (!name.length)
        return nil;
    MTLLinkedFunctions *linked = [self visibleFunctionStage:stage].linked;
    for (id<MTLFunction> fn in linked.functions)
        if ([fn.name isEqualToString:name])
            return [self functionHandleWithFunction:fn stage:stage];
    for (NSString *key in linked.groups)
        for (id<MTLFunction> fn in linked.groups[key])
            if ([fn.name isEqualToString:name])
                return [self functionHandleWithFunction:fn stage:stage];
    return nil;
}

- (nullable id<MTLFunctionHandle>)vertexFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageVertex];
}

- (nullable id<MTLFunctionHandle>)fragmentFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageFragment];
}

- (nullable id<MTLFunctionHandle>)tileFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageTile];
}

- (nullable id<MTLFunctionHandle>)objectFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageObject];
}

- (nullable id<MTLFunctionHandle>)meshFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageMesh];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
                                            (MTLVisibleFunctionTableDescriptor *)descriptor
                                                                        stage:(MTLRenderStages)stage {
    const auto target = [self visibleFunctionStage:stage];
    if (target.stage == NVAIR_STAGE_UNKNOWN)
        return nil;
    return static_cast<id<MTLVisibleFunctionTable>>([[NVMTLVisibleFunctionTable alloc]
        initWithDevice:_nvDevice
         functionCount:descriptor.functionCount
          functionType:MTLFunctionTypeVisible
              pipeline:self
                 stage:target.stage]);
}

- (nullable id<MTLIntersectionFunctionTable>)newIntersectionFunctionTableWithDescriptor:
                                                 (MTLIntersectionFunctionTableDescriptor *)descriptor
                                                                                  stage:(MTLRenderStages)stage {
    return newIntersectionTable(_nvDevice, self, [self visibleFunctionStage:stage].stage, descriptor.functionCount);
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromVertexStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageVertex];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromFragmentStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageFragment];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromTileStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageTile];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromObjectStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageObject];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromMeshStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageMesh];
}

@end

static NSUInteger computeMaxThreadsForResult(const NVAirShaderResult *res, NSUInteger maxTgMem) {
    const uint32_t maxWarps = (res && res->max_warps_per_sm > 0u) ? static_cast<uint32_t>(res->max_warps_per_sm)
                                                                  : NVAIR_MAX_WORKGROUP_THREADS / NVAIR_WARP_SIZE;
    uint32_t maxThreads = maxWarps * NVAIR_WARP_SIZE;
    if (res && res->smem_scratch_per_thread > 0u && maxTgMem > 0u) {
        uint32_t maxBySmem = static_cast<uint32_t>(maxTgMem / res->smem_scratch_per_thread) & ~(NVAIR_WARP_SIZE - 1u);
        if (maxBySmem < maxThreads) {
            maxThreads = maxBySmem;
        }
    }
    maxThreads = std::clamp(maxThreads, NVAIR_WARP_SIZE, NVAIR_MAX_WORKGROUP_THREADS);
    if (res && res->reflection.max_threads_per_threadgroup)
        maxThreads = std::min<uint32_t>(maxThreads, res->reflection.max_threads_per_threadgroup);
    return maxThreads;
}

static uint8_t airAccessToBindingMask(NVAirAccess access, uint32_t addrSpace) {
    if (addrSpace == 2u) {
        return static_cast<uint8_t>(kNVMTLResAccessRead);
    }
    switch (access) {
    case NVAIR_ACCESS_READ:
    case NVAIR_ACCESS_SAMPLE:
        return static_cast<uint8_t>(kNVMTLResAccessRead);
    case NVAIR_ACCESS_WRITE:
        return static_cast<uint8_t>(kNVMTLResAccessWrite);
    case NVAIR_ACCESS_READ_WRITE:
    default:
        return static_cast<uint8_t>(kNVMTLResAccessReadWrite);
    }
}

static void buildComputeBindingSummary(const NVAirShaderResult *res, NVMTLComputeBindingSummary *out) {
    memset(out, 0, sizeof(*out));
    if (!res) {
        return;
    }
    const uint32_t numBindings = res->reflection.num_bindings;
    out->numBindings = numBindings;
    out->activeBufMask = res->reflection.stage_input_buffer_mask;
    for (uint32_t mask = out->activeBufMask; mask; mask &= mask - 1u)
        out->bufAcc[__builtin_ctz(mask)] = kNVMTLResAccessRead;
    for (uint32_t bi = 0u; bi < numBindings; ++bi) {
        const NVAirBinding &b = res->reflection.bindings[bi];
        const uint8_t acc = airAccessToBindingMask(b.access, b.address_space);
        const uint32_t count = b.array_size ? b.array_size : 1u;
        if (b.kind == NVAIR_BINDING_BUFFER || nvair_is_indirect_binding(b.kind)) {
            if (b.kind == NVAIR_BINDING_INDIRECT_BUFFER) {
                out->hasIndirectArgBuf = true;
            }
            for (uint32_t k = 0u; k < count && b.slot + k < NV_ROOT_CBUF_MAX_BUFFERS; ++k) {
                const uint32_t s = b.slot + k;
                out->bufAcc[s] |= acc;
                out->activeBufMask |= (1u << s);
            }
        } else if (b.kind == NVAIR_BINDING_TEXTURE) {
            for (uint32_t k = 0u; k < count && b.slot + k < NV_ROOT_CBUF_MAX_TEXTURES; ++k) {
                const uint32_t s = b.slot + k;
                out->texAcc[s] |= acc;
                out->activeTexMask[s >> 6] |= (1ull << (s & 63u));
            }
        } else if (b.kind == NVAIR_BINDING_THREADGROUP && b.slot < NV_ROOT_CBUF_MAX_TG_BUFFERS) {
            out->tgBindMask |= (1u << b.slot);
        }
    }
}

static bool computeThreadgroupRequirements(MTLComputePipelineDescriptor *desc,
                                           uint16_t &limit,
                                           uint16_t (&shape)[3],
                                           NSError **error) {
    MTLSize required {};
    if (@available(macOS 26.0, *)) {
        required = desc.requiredThreadsPerThreadgroup;
    }
    const NSUInteger maximum = desc.maxTotalThreadsPerThreadgroup;
    const uint32_t count = nvair_workgroup_threads(required.width, required.height, required.depth);
    if (maximum > NVAIR_MAX_WORKGROUP_THREADS ||
        (maximum && count > maximum) ||
        (!count && (required.width || required.height || required.depth))) {
        if (error) {
            *error = [NSError
                errorWithDomain:@"NVMTLDriver"
                           code:NVAIR_ERR_INVALID_ARG
                       userInfo:@ {NSLocalizedDescriptionKey : @"Invalid compute threadgroup dimensions or limit"}];
        }
        return false;
    }
    limit = static_cast<uint16_t>(maximum);
    shape[0] = static_cast<uint16_t>(required.width);
    shape[1] = static_cast<uint16_t>(required.height);
    shape[2] = static_cast<uint16_t>(required.depth);
    return true;
}

// A name-only pipeline has no AIR from which to rebuild its edge shader.
static void nonuniformArchiveKey(const uint8_t primary[kNVMTLCacheKeyBytes], uint8_t key[kNVMTLCacheKeyBytes]) {
    nvair_sha256(primary, kNVMTLCacheKeyBytes, key);
}

static bool compatibleInlineSamplers(const NVAirShaderResult *primary, const NVAirShaderResult *candidate) {
    // Dispatch reuses the primary pipeline's inline sampler handles in slot order.
    const uint32_t count = primary->reflection.num_inline_samplers;
    if (count > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS || candidate->reflection.num_inline_samplers != count) {
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (primary->reflection.inline_samplers[i].raw_bits != candidate->reflection.inline_samplers[i].raw_bits) {
            return false;
        }
    }
    return true;
}

static bool compatibleSingleWarpResult(const NVAirShaderResult *primary, const NVAirShaderResult *candidate) {
    if (!candidate ||
        candidate->stage != NVAIR_STAGE_COMPUTE ||
        candidate->smem_scratch_per_thread != 2u * primary->smem_scratch_per_thread ||
        candidate->slm_size ||
        candidate->num_gprs >= primary->num_gprs) {
        return false;
    }
    return compatibleInlineSamplers(primary, candidate);
}

struct NVMTLComputeVariant {
    std::once_flag once;
    NVAirShaderResult *result = nullptr;
    NVMTLComputeBindingSummary bindings {};
    NVMTLShaderCodeSlice slice {};
    NVMTLBuffer *__strong buffer = nil;
    ~NVMTLComputeVariant() {
        if (result) {
            nvair_result_destroy(result);
        }
    }
};

@implementation NVMTLComputePipelineState {
    NVMTLDevice *_nvDevice;
    MTLComputePipelineDescriptor *_extensibleDescriptor;
    id<MTLFunction> _computeFunction;
    MTLStageInputOutputDescriptor *_stageInput;
    MTLLinkedFunctions *_linkedFunctions;
    NSArray<id<MTLDynamicLibrary>> *_preloadedLibraries;
    NVMTLLinkedFunctions _functionsByName;
    NVAirShaderResult *_airResult;
    NVMTLComputeBindingSummary _bindingSummary;
    NVMTLShaderCodeSlice _codeSlice;
    NVMTLBuffer *_shaderBuffer;
    uint32_t _inlineSamplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    NSUInteger _maxTotalThreadsPerThreadgroup;
    uint16_t _requestedMaxThreads;
    uint16_t _requiredSize[3];
    NVMTLComputeVariant _disjoint;
    NVMTLComputeVariant _disjointSingleWarp;
    NVMTLComputeVariant _disjointNonuniform;
    NVMTLComputeVariant _singleWarp;
    NVMTLComputeVariant _nonuniform;
    BOOL _disableHwCbufs;
    BOOL _openCL;
    BOOL _archiveOnly;
    uint64_t _icbTemplateGpuVa;
}

- (NSUInteger)allocatedSize {
    return NVMTLAllocationSize(@[ self ]);
}
- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (MTLComputePipelineReflection *)reflectionWithOptions:(MTLPipelineOption)options {
    if (!(options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo))) {
        return nil;
    }
    if (_openCL) {
        return _airResult ? openCLReflection(_nvDevice, _computeFunction, *_airResult) : nil;
    }
    return NVMTLBuildComputePipelineReflection(_nvDevice, _computeFunction, options, self);
}

- (const NVAirShaderResult *)airResult {
    return _airResult;
}
- (NVMTLShaderCodeSlice)codeSlice {
    return _codeSlice;
}
- (nullable NVMTLBuffer *)shaderBuffer {
    return _shaderBuffer;
}
- (const uint32_t *)inlineSamplers {
    return _inlineSamplers;
}
- (NSUInteger)maxTotalThreadsPerThreadgroup {
    return _maxTotalThreadsPerThreadgroup;
}
- (MTLSize)requiredThreadsPerThreadgroup {
    if (!_airResult || !_airResult->reflection.has_fixed_workgroup_size)
        return MTLSizeMake(0, 0, 0);
    const auto &shape = _airResult->reflection.workgroup_size;
    return MTLSizeMake(shape[0], shape[1], shape[2]);
}
- (NSUInteger)threadExecutionWidth {
    return NVAIR_WARP_SIZE;
}
- (NSUInteger)staticThreadgroupMemoryLength {
    if (!_airResult || _airResult->smem_scratch_per_thread > 0u) {
        return 0u;
    }
    return _airResult->smem_size;
}
- (uint64_t)icbTemplateGpuVa {
    return _icbTemplateGpuVa;
}
- (BOOL)supportIndirectCommandBuffers {
    return _icbTemplateGpuVa != 0u;
}
- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_icbTemplateGpuVa};
    return rid;
}
- (uint64_t)uniqueIdentifier {
    return _icbTemplateGpuVa;
}

- (BOOL)prepareNonuniformVariant:(NSError **)error {
    std::call_once(_nonuniform.once, [self, error] {
        NVMTLComputeVariant &variant = self->_nonuniform;
        if (!variant.result && self->_computeFunction && !self->_archiveOnly) {
            variant.result = compileFunctionToAir(self->_nvDevice,
                                                  self->_computeFunction,
                                                  self->_linkedFunctions,
                                                  self->_preloadedLibraries,
                                                  nil,
                                                  MTLPipelineOptionNone,
                                                  static_cast<uint16_t>(self->_maxTotalThreadsPerThreadgroup),
                                                  nullptr,
                                                  nullptr,
                                                  nil,
                                                  self->_disableHwCbufs,
                                                  YES,
                                                  self->_openCL,
                                                  nullptr,
                                                  0,
                                                  self->_stageInput);
        }
        if (variant.result) {
            variant.slice = [self->_nvDevice uploadShaderResult:variant.result includeSph:NO error:error];
            if (variant.slice.valid) {
                buildComputeBindingSummary(variant.result, &variant.bindings);
                variant.buffer = variant.slice.backingBuffer;
            }
        }
    });
    return _nonuniform.slice.valid;
}

- (const NVAirShaderResult *_Nullable)
    airResultForThreadsPerGroup:(MTLSize)threads
                     nonuniform:(BOOL)nonuniform
                disjointBuffers:(BOOL)disjointBuffers
                   outCodeSlice:(NVMTLShaderCodeSlice *)outSlice
                outShaderBuffer:(NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outBuffer
              outBindingSummary:(const NVMTLComputeBindingSummary *_Nullable *_Nullable)outSummary {
    if (!_airResult || !nvair_workgroup_fits(&_airResult->reflection, threads.width, threads.height, threads.depth)) {
        return nullptr;
    }
    const NSUInteger totalThreads = threads.width * threads.height * threads.depth;
    if (totalThreads > _maxTotalThreadsPerThreadgroup) {
        return nullptr;
    }
    const NVMTLComputeVariant *variant = nullptr;
    if (nonuniform) {
        if (![self prepareNonuniformVariant:nullptr] ||
            totalThreads > computeMaxThreadsForResult(_nonuniform.result, [_nvDevice maxThreadgroupMemoryLength])) {
            return nullptr;
        }
        variant = &_nonuniform;
    } else if (totalThreads <= NVAIR_WARP_SIZE && _singleWarp.slice.valid) {
        variant = &_singleWarp;
    }
    if (disjointBuffers && !_archiveOnly && _computeFunction) {
        const bool single = variant == &_singleWarp;
        auto &fast = nonuniform ? _disjointNonuniform : (single ? _disjointSingleWarp : _disjoint);
        // Edge grids need their own origin arithmetic and single-warp shaders have a different scratch budget.
        std::call_once(fast.once, [&] {
            const auto *base = variant ? variant->result : _airResult;
            const auto &proof = _airResult->reflection;
            const uint16_t limit = nonuniform ? static_cast<uint16_t>(_maxTotalThreadsPerThreadgroup)
                                              : (single ? NVAIR_WARP_SIZE : _requestedMaxThreads);
            auto *result = compileFunctionToAir(_nvDevice,
                                                _computeFunction,
                                                _linkedFunctions,
                                                _preloadedLibraries,
                                                nil,
                                                MTLPipelineOptionNone,
                                                limit,
                                                nullptr,
                                                nullptr,
                                                nil,
                                                _disableHwCbufs,
                                                nonuniform,
                                                _openCL,
                                                nonuniform ? nullptr : _requiredSize,
                                                proof.disjoint_ro_buffer_mask,
                                                _stageInput);
            if (!result ||
                !result->reflection.requires_disjoint_buffers ||
                result->reflection.disjoint_ro_buffer_mask != proof.disjoint_ro_buffer_mask ||
                result->reflection.writable_buffer_mask != proof.writable_buffer_mask ||
                !compatibleInlineSamplers(base, result) ||
                result->smem_scratch_per_thread != base->smem_scratch_per_thread ||
                result->smem_size != base->smem_size ||
                memcmp(result->local_size, base->local_size, sizeof(result->local_size))) {
                nvair_result_destroy(result);
                return;
            }
            fast.slice = [_nvDevice uploadShaderResult:result includeSph:NO error:nil];
            if (!fast.slice.valid) {
                nvair_result_destroy(result);
                return;
            }
            fast.result = result;
            fast.buffer = fast.slice.backingBuffer;
            buildComputeBindingSummary(result, &fast.bindings);
        });
        if (fast.result &&
            totalThreads <= computeMaxThreadsForResult(fast.result, [_nvDevice maxThreadgroupMemoryLength]))
            variant = &fast;
    }
    if (outSlice)
        *outSlice = variant ? variant->slice : _codeSlice;
    if (outBuffer)
        *outBuffer = variant ? variant->buffer : _shaderBuffer;
    if (outSummary)
        *outSummary = variant ? &variant->bindings : &_bindingSummary;
    return variant ? variant->result : _airResult;
}

- (BOOL)finalizeComputeResultWithDevice:(NVMTLDevice *)device
                          reqMaxThreads:(uint16_t)reqMaxThreads
                                  error:(NSError **)error {
    auto fail = [&](NVAirStatus status, NSString *reason) {
        if (error)
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:status
                                     userInfo:@{NSLocalizedDescriptionKey : reason}];
        return NO;
    };
    _maxTotalThreadsPerThreadgroup = computeMaxThreadsForResult(_airResult, [device maxThreadgroupMemoryLength]);
    if (reqMaxThreads)
        _maxTotalThreadsPerThreadgroup = MIN(_maxTotalThreadsPerThreadgroup, reqMaxThreads);
    const auto &reflection = _airResult->reflection;
    if (reflection.has_fixed_workgroup_size) {
        const auto &size = reflection.workgroup_size;
        const uint32_t count = nvair_workgroup_threads(size[0], size[1], size[2]);
        if (!count || count > _maxTotalThreadsPerThreadgroup)
            return fail(NVAIR_ERR_INVALID_ARG, @"Required compute threadgroup exceeds the pipeline limit");
    }
    if (reflection.num_inline_samplers > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS)
        return fail(NVAIR_ERR_UNSUPPORTED_IR, @"Too many inline compute samplers");
    for (uint32_t i = 0; i < reflection.num_inline_samplers; ++i) {
        _inlineSamplers[i] = [device allocateInlineSamplerHandle:&reflection.inline_samplers[i]];
        if (!_inlineSamplers[i])
            return fail(NVAIR_ERR_OUT_OF_MEMORY, @"Cannot allocate an inline compute sampler");
    }
    _codeSlice = [device uploadShaderResult:_airResult includeSph:NO error:error];
    if (!_codeSlice.valid)
        return NO;
    buildComputeBindingSummary(_airResult, &_bindingSummary);
    _shaderBuffer = _codeSlice.backingBuffer;
    return YES;
}

- (BOOL)buildComputeTemplate:(NSError **)error {
    // A GPU-written command can select either a full grid or any of its edge boxes.
    const bool fixed = _airResult->reflection.has_fixed_workgroup_size;
    if (!fixed && ![self prepareNonuniformVariant:error]) {
        return NO;
    }
    const auto &slice = fixed ? _codeSlice : _nonuniform.slice;
    const auto *res = fixed ? _airResult : _nonuniform.result;
    const auto &summary = fixed ? _bindingSummary : _nonuniform.bindings;
    NVAirIcbComputeTemplate data {};
    const uint32_t bytes = _nvDevice.qmdSizeBytes;
    if (!res ||
        !slice.valid ||
        res->reflection.num_hw_cbufs ||
        res->smem_scratch_per_thread ||
        res->reflection.num_inline_samplers > NV_ROOT_CBUF_MAX_INLINE_SAMPLERS ||
        !bytes ||
        bytes > sizeof(data.qmd)) {
        return NO;
    }
    data.rodata = slice.rodataGpuVa;
    data.smem = res->smem_size;
    data.tg_mask = summary.tgBindMask;
    data.smem_limit = data.tg_mask ? static_cast<uint32_t>([_nvDevice maxThreadgroupMemoryLength]) : data.smem;
    _maxTotalThreadsPerThreadgroup =
        MIN(_maxTotalThreadsPerThreadgroup, computeMaxThreadsForResult(res, data.smem_limit));
    data.max_threads = static_cast<uint32_t>(_maxTotalThreadsPerThreadgroup);
    for (uint32_t i = 0; i < res->reflection.num_inline_samplers; ++i) {
        data.inline_samplers[i] = [_nvDevice allocateInlineSamplerHandle:&res->reflection.inline_samplers[i]];
        if (!data.inline_samplers[i]) {
            return NO;
        }
    }
    NVAirQmdDesc qd {};
    qd.program_addr = slice.gpuVa;
    qd.smem_size = data.smem_limit;
    for (unsigned i = 0; i < 3; ++i) {
        qd.grid_size[i] = 1u;
        qd.local_size[i] = fixed ? res->reflection.workgroup_size[i] : 1u;
        data.fixed_size[i] = fixed ? res->reflection.workgroup_size[i] : 0u;
    }
    qd.num_cbufs = 1u;
    qd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
    qd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
    if (nvair_fill_qmd(_nvDevice.airCompiler, res, &qd, data.qmd, bytes) != NVAIR_OK) {
        return NO;
    }
    _icbTemplateGpuVa = [_nvDevice publishComputeTemplate:&data shader:res backing:&_icbTemplateBacking];
    _icbShaderBuffer = slice.backingBuffer;
    return _icbTemplateGpuVa != 0u;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               function:(id<MTLFunction>)function
                             descriptor:(nullable MTLComputePipelineDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    return [self initWithDevice:device
                       function:function
                     descriptor:descriptor
                        options:MTLPipelineOptionNone
                          error:error];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               function:(id<MTLFunction>)function
                             descriptor:(nullable MTLComputePipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !function) {
        return nil;
    }

    if (!validFunctionStage(function, MTLFunctionTypeKernel, error))
        return nil;
    MTLComputePipelineDescriptor *desc = descriptor;
    if (!desc) {
        desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = function;
    }

    self = [super initWithDevice:device pipelineStateDescriptor:desc];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    if (desc.supportAddingBinaryFunctions)
        _extensibleDescriptor = [desc copy];
    _computeFunction = function;
    _stageInput = [desc.stageInputDescriptor copy];
    _linkedFunctions = [desc.linkedFunctions copy];
    NSMutableArray<id<MTLDynamicLibrary>> *preloaded = [NSMutableArray array];
    if (desc.preloadedLibraries.count > 0u) {
        [preloaded addObjectsFromArray:desc.preloadedLibraries];
    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (desc.insertLibraries.count > 0u) {
        [preloaded addObjectsFromArray:desc.insertLibraries];
    }
#pragma clang diagnostic pop
    _preloadedLibraries = preloaded.count > 0u ? [preloaded copy] : nil;
    if (!computeThreadgroupRequirements(desc, _requestedMaxThreads, _requiredSize, error)) {
        return nil;
    }
    _openCL = usesOpenCL(desc);
    _archiveOnly = (options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0;
    _disableHwCbufs = desc.supportIndirectCommandBuffers;
    _airResult = compileFunctionToAir(device,
                                      function,
                                      _linkedFunctions,
                                      _preloadedLibraries,
                                      desc.binaryArchives,
                                      options,
                                      _requestedMaxThreads,
                                      &_functionsByName,
                                      nullptr,
                                      error,
                                      _disableHwCbufs,
                                      NO,
                                      _openCL,
                                      _requiredSize,
                                      0,
                                      _stageInput);
    if (!_airResult) {
        return nil;
    }
    if (![self finalizeComputeResultWithDevice:device reqMaxThreads:_requestedMaxThreads error:error]) {
        return nil;
    }
    if (_airResult->prefer_unsplit_single_warp &&
        !_airResult->reflection.has_fixed_workgroup_size &&
        !_bindingSummary.tgBindMask &&
        _functionsByName.empty() &&
        !_preloadedLibraries &&
        !desc.binaryArchives.count &&
        !_archiveOnly) {
        NVAirShaderResult *candidate = compileFunctionToAir(device,
                                                            function,
                                                            nil,
                                                            nil,
                                                            nil,
                                                            MTLPipelineOptionNone,
                                                            NVAIR_WARP_SIZE,
                                                            nullptr,
                                                            nullptr,
                                                            nil,
                                                            _disableHwCbufs,
                                                            NO,
                                                            _openCL,
                                                            _requiredSize,
                                                            0,
                                                            _stageInput);
        if (compatibleSingleWarpResult(_airResult, candidate)) {
            _singleWarp.slice = [device uploadShaderResult:candidate includeSph:NO error:nil];
            if (_singleWarp.slice.valid) {
                _singleWarp.result = candidate;
                buildComputeBindingSummary(candidate, &_singleWarp.bindings);
                _singleWarp.buffer = _singleWarp.slice.backingBuffer;
            }
        }
        if (!_singleWarp.result) {
            nvair_result_destroy(candidate);
        }
    }
    for (id<MTLBinaryArchive> archive in desc.binaryArchives) {
        if ([archive isKindOfClass:[NVMTLBinaryArchive class]] &&
            [self loadNonuniformVariantFromArchive:static_cast<NVMTLBinaryArchive *>(archive)]) {
            break;
        }
    }
    if (desc.supportIndirectCommandBuffers &&
        !_airResult->reflection.has_fixed_workgroup_size &&
        _archiveOnly &&
        !_nonuniform.result) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorUnexpectedElement
                                     userInfo:@{NSLocalizedDescriptionKey : @"Missing indirect compute grid variant"}];
        }
        return nil;
    }
    NSError *uploadError = nil;
    if (desc.supportIndirectCommandBuffers && ![self buildComputeTemplate:&uploadError]) {
        if (error) {
            *error =
                uploadError
                    ?: [NSError errorWithDomain:@"NVMTLDriver"
                                           code:NVAIR_ERR_UNSUPPORTED_IR
                                       userInfo:@{
                                           NSLocalizedDescriptionKey : @"Cannot prepare the indirect compute pipeline"
                                       }];
        }
        return nil;
    }
    return self;
}

- (BOOL)loadNonuniformVariantFromArchive:(NVMTLBinaryArchive *)archive {
    uint8_t key[kNVMTLCacheKeyBytes] {};
    nonuniformArchiveKey(_airResult->cache_key, key);
    NVAirShaderResult *res = [archive copyResultForKey:key];
    if (!res || res->stage != NVAIR_STAGE_COMPUTE || res->reflection.requires_disjoint_buffers) {
        nvair_result_destroy(res);
        return NO;
    }
    _nonuniform.result = res;
    return YES;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                      precompiledResult:(NVAirShaderResult *)result
                                archive:(NVMTLBinaryArchive *)archive
                             maxThreads:(uint16_t)maxThreads
                                  label:(nullable NSString *)label
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !result) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_INVALID_ARG
                                     userInfo:@{NSLocalizedDescriptionKey : @"Missing precompiled shader result"}];
        }
        return nil;
    }

    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.label = label;
    self = [super initWithDevice:device pipelineStateDescriptor:desc];
    if (!self) {
        nvair_result_destroy(result);
        return nil;
    }
    _nvDevice = device;
    _airResult = result;
    if (![self finalizeComputeResultWithDevice:device reqMaxThreads:maxThreads error:error]) {
        return nil;
    }
    // Older fixed-size archives have no origin-aware variant and can still serve unsplit grids.
    if (![self loadNonuniformVariantFromArchive:archive] && !result->reflection.has_fixed_workgroup_size) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorUnexpectedElement
                                     userInfo:@{NSLocalizedDescriptionKey : @"Missing non-uniform compute variant"}];
        }
        return nil;
    }
    return self;
}

- (nullable id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function {
    const uint64_t fid = linkedFunctionId(_nvDevice, _linkedFunctions, function);
    if (!fid)
        return nil;
    return static_cast<id<MTLFunctionHandle>>([[NVMTLFunctionHandle alloc] initWithName:function.name
                                                                           functionType:function.functionType
                                                                                 device:_nvDevice
                                                                               pipeline:self
                                                                                  stage:NVAIR_STAGE_COMPUTE
                                                                             functionId:fid]);
}

- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTLFunction>)function {
    if (![function respondsToSelector:@selector(device)] || ![_linkedFunctions.binaryFunctions containsObject:function])
        return nil;
    return [self functionHandleWithFunction:function];
}

- (nullable id<MTLFunctionHandle>)functionHandleWithName:(NSString *)name {
    if (!name.length)
        return nil;
    auto it = _functionsByName.find(name.UTF8String);
    if (it == _functionsByName.end())
        return nil;
    for (id<MTLFunction> fn in _linkedFunctions.privateFunctions)
        if ([fn.name isEqualToString:name])
            return nil;
    return static_cast<id<MTLFunctionHandle>>([[NVMTLFunctionHandle alloc] initWithName:name
                                                                           functionType:it->second.type
                                                                                 device:_nvDevice
                                                                               pipeline:self
                                                                                  stage:NVAIR_STAGE_COMPUTE
                                                                             functionId:it->second.functionId]);
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return static_cast<id<MTLVisibleFunctionTable>>([[NVMTLVisibleFunctionTable alloc]
        initWithDevice:_nvDevice
         functionCount:descriptor.functionCount
          functionType:MTLFunctionTypeVisible
              pipeline:self
                 stage:NVAIR_STAGE_COMPUTE]);
}

- (nullable id<MTLIntersectionFunctionTable>)newIntersectionFunctionTableWithDescriptor:
    (MTLIntersectionFunctionTableDescriptor *)descriptor {
    return newIntersectionTable(_nvDevice, self, NVAIR_STAGE_COMPUTE, descriptor.functionCount);
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithAdditionalBinaryFunctions:(NSArray<id<MTLFunction>> *)functions
                                                   error:(NSError *_Nullable *_Nullable)error {
    if (functions.count && !_extensibleDescriptor) {
        if (error)
            *error = linkedFunctionError(@"Pipeline does not support adding binary functions");
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [_extensibleDescriptor copy];
    if (!desc) {
        desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = _computeFunction;
        desc.stageInputDescriptor = _stageInput;
        desc.supportIndirectCommandBuffers = self.supportIndirectCommandBuffers;
        desc.maxTotalThreadsPerThreadgroup = _requestedMaxThreads;
        if (@available(macOS 26.0, *))
            desc.requiredThreadsPerThreadgroup = self.requiredThreadsPerThreadgroup;
        if (_preloadedLibraries.count)
            desc.preloadedLibraries = _preloadedLibraries;
    }
    MTLLinkedFunctions *lf = _linkedFunctions ? [_linkedFunctions copy] : [[MTLLinkedFunctions alloc] init];
    lf.binaryFunctions =
        lf.binaryFunctions.count ? [lf.binaryFunctions arrayByAddingObjectsFromArray:functions] : functions;
    desc.linkedFunctions = lf;
    return [_nvDevice newComputePipelineStateWithDescriptor:desc error:error];
}

- (void)dealloc {
    if (_airResult) {
        nvair_result_destroy(_airResult);
        _airResult = nullptr;
    }
}

@end

@protocol NVMTLLibraryArchiveSPI <NSObject>
- (nullable id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                                   destinationArchive:(NVMTLBinaryArchive *)archive
                                                error:(NSError **)error;
@end

@interface NVMTLBinaryArchive (CompiledEntries)
- (BOOL)storeCompiledResult:(const NVAirShaderResult *)result
                        key:(const uint8_t[kNVMTLCacheKeyBytes])key
                       name:(nullable NSString *)name
                      error:(NSError *_Nullable *_Nullable)error;
- (BOOL)storeCompiledResult:(const NVAirShaderResult *)result
                        key:(const uint8_t[kNVMTLCacheKeyBytes])key
                       name:(nullable NSString *)name
                 maxThreads:(uint16_t)maxThreads
                      error:(NSError *_Nullable *_Nullable)error;
@end

@implementation NVMTLBinaryArchive (Compilation)

- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                          options:(NSUInteger)options
                                            error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (!descriptor || !descriptor.computeFunction) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorCompilationFailure
                       userInfo:@{NSLocalizedDescriptionKey : @"Compute pipeline descriptor missing computeFunction"}];
        }
        return NO;
    }
    if (!validFunctionStage(descriptor.computeFunction, MTLFunctionTypeKernel, error))
        return NO;
    NSMutableArray<id<MTLDynamicLibrary>> *preloaded = [NSMutableArray array];
    if (descriptor.preloadedLibraries.count > 0u) {
        [preloaded addObjectsFromArray:descriptor.preloadedLibraries];
    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (descriptor.insertLibraries.count > 0u) {
        [preloaded addObjectsFromArray:descriptor.insertLibraries];
    }
#pragma clang diagnostic pop
    uint16_t reqMaxThreads, requiredSize[3];
    if (!computeThreadgroupRequirements(descriptor, reqMaxThreads, requiredSize, error)) {
        return NO;
    }
    auto compile = [&](bool nonuniform, uint8_t *key) {
        return compileFunctionToAir(static_cast<NVMTLDevice *>(self.device),
                                    descriptor.computeFunction,
                                    descriptor.linkedFunctions,
                                    preloaded.count > 0u ? preloaded : nil,
                                    descriptor.binaryArchives,
                                    MTLPipelineOptionNone,
                                    reqMaxThreads,
                                    nullptr,
                                    key,
                                    error,
                                    descriptor.supportIndirectCommandBuffers,
                                    nonuniform,
                                    usesOpenCL(descriptor),
                                    nonuniform ? nullptr : requiredSize,
                                    0,
                                    descriptor.stageInputDescriptor);
    };
    uint8_t key[kNVMTLCacheKeyBytes] {};
    NVAirShaderResult *res = compile(false, key);
    if (!res) {
        return NO;
    }
    uint8_t edgeKey[kNVMTLCacheKeyBytes] {};
    nonuniformArchiveKey(key, edgeKey);
    NVAirShaderResult *edge = compile(true, nullptr);
    BOOL ok = edge && [self storeCompiledResult:edge key:edgeKey name:nil error:error];
    nvair_result_destroy(edge);
    if (ok) {
        ok = [self storeCompiledResult:res
                                   key:key
                                  name:descriptor.computeFunction.name
                            maxThreads:reqMaxThreads
                                 error:error];
    }
    nvair_result_destroy(res);
    return ok;
}

- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                            error:(NSError *_Nullable *_Nullable)error {
    return [self addComputePipelineFunctionsWithDescriptor:descriptor options:0u error:error];
}

- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                         options:(NSUInteger)options
                                           error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (!descriptor || (!descriptor.vertexFunction && !descriptor.fragmentFunction)) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorCompilationFailure
                       userInfo:@{NSLocalizedDescriptionKey : @"Render pipeline descriptor has no shader functions"}];
        }
        return NO;
    }
    if (!validRenderStages(descriptor, error) ||
        !validRasterSampleCount(static_cast<NVMTLDevice *>(self.device), descriptor.rasterSampleCount, error))
        return NO;
    const BOOL indirect = descriptor.supportIndirectCommandBuffers;
    bool promoted = false;
    for (bool variant : {false, true}) {
        // An inherited ICB can require both stages without promoted buffers, even for a direct pipeline.
        if (variant && (indirect || !promoted))
            break;
        const BOOL disableHwCbufs = indirect || variant;
        auto store = [&](NVAirShaderResult *result, const uint8_t *key, NSString *name) {
            promoted |= result->reflection.num_hw_cbufs != 0;
            BOOL ok = [self storeCompiledResult:result key:key name:variant ? nil : name error:error];
            nvair_result_destroy(result);
            return ok;
        };
        std::vector<NVAirStageIO> vsOutputs;
        if (descriptor.vertexFunction) {
            uint8_t key[kNVMTLCacheKeyBytes] {};
            NVAirShaderResult *vs = compileVertex(static_cast<NVMTLDevice *>(self.device),
                                                  descriptor,
                                                  MTLPipelineOptionNone,
                                                  key,
                                                  error,
                                                  nullptr,
                                                  disableHwCbufs);
            if (!vs) {
                return NO;
            }
            for (uint32_t i = 0u; i < vs->reflection.num_stage_ios; ++i) {
                if (vs->reflection.stage_ios[i].is_output) {
                    vsOutputs.push_back(vs->reflection.stage_ios[i]);
                }
            }
            if (!store(vs, key, descriptor.vertexFunction.name))
                return NO;
        }
        if (descriptor.fragmentFunction) {
            MTLLinkedFunctions *fLinked = descriptor.fragmentLinkedFunctions;
            NSArray<id<MTLDynamicLibrary>> *fPreloaded = descriptor.fragmentPreloadedLibraries;
            uint8_t key[kNVMTLCacheKeyBytes] {};
            NVAirShaderResult *fs = compileFunctionToAirEx(static_cast<NVMTLDevice *>(self.device),
                                                           descriptor.fragmentFunction,
                                                           fLinked,
                                                           fPreloaded,
                                                           descriptor.binaryArchives,
                                                           MTLPipelineOptionNone,
                                                           0u,
                                                           nullptr,
                                                           NO,
                                                           vsOutputs.empty() ? nullptr : vsOutputs.data(),
                                                           static_cast<uint32_t>(vsOutputs.size()),
                                                           nullptr,
                                                           nullptr,
                                                           key,
                                                           error,
                                                           disableHwCbufs);
            if (!fs) {
                return NO;
            }
            if (!store(fs, key, descriptor.fragmentFunction.name))
                return NO;
        }
    }
    return YES;
}

- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                           error:(NSError *_Nullable *_Nullable)error {
    return [self addRenderPipelineFunctionsWithDescriptor:descriptor options:0u error:error];
}

- (BOOL)addMeshRenderPipelineFunctionsWithDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                             options:(NSUInteger)options
                                               error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (!descriptor || !descriptor.meshFunction) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorCompilationFailure
                       userInfo:@{NSLocalizedDescriptionKey : @"Mesh pipeline descriptor requires meshFunction"}];
        }
        return NO;
    }
    if (!validRenderStages(descriptor, error) ||
        !validRasterSampleCount(static_cast<NVMTLDevice *>(self.device), descriptor.rasterSampleCount, error))
        return NO;
    BOOL disableHwCbufs = meshIndirectCommands(descriptor);
    NVMTLMeshProgram program;
    if (!program.prepare(static_cast<NVMTLDevice *>(self.device), descriptor, MTLPipelineOptionNone, error))
        return NO;
    MTLLinkedFunctions *fLinked = nil;
    if (@available(macOS 14.0, *)) {
        fLinked = descriptor.fragmentLinkedFunctions;
    }
    NSArray<id<MTLBinaryArchive>> *binArchives = nil;
    if (@available(macOS 15.0, *)) {
        binArchives = descriptor.binaryArchives;
    }
    if (descriptor.objectFunction) {
        if (![self storeCompiledResult:program.object.get()
                                   key:program.object->cache_key
                                  name:descriptor.objectFunction.name
                                 error:error])
            return NO;
    }
    std::vector<NVAirStageIO> meshOutputs;
    uint32_t meshPrimOmap[4] {};
    bool hasGs = false;
    {
        auto *ms = program.mesh.get();
        for (uint32_t i = 0u; i < ms->reflection.num_stage_ios; ++i) {
            if (ms->reflection.stage_ios[i].is_output) {
                meshOutputs.push_back(ms->reflection.stage_ios[i]);
            }
        }
        if (ms->has_gs_sph) {
            hasGs = true;
            for (uint32_t w = 0u; w < 4u; ++w) {
                meshPrimOmap[w] = (ms->gs_sph[13u + w] >> 16) | (ms->gs_sph[14u + w] << 16);
            }
        }
        if (![self storeCompiledResult:ms key:ms->cache_key name:descriptor.meshFunction.name error:error]) {
            return NO;
        }
    }
    if (descriptor.fragmentFunction) {
        uint8_t key[kNVMTLCacheKeyBytes] {};
        NVAirShaderResult *fs =
            compileFunctionToAirEx(static_cast<NVMTLDevice *>(self.device),
                                   descriptor.fragmentFunction,
                                   fLinked,
                                   meshPreloaded(descriptor, sel_registerName("fragmentPreloadedLibraries")),
                                   binArchives,
                                   MTLPipelineOptionNone,
                                   0u,
                                   nullptr,
                                   NO,
                                   meshOutputs.empty() ? nullptr : meshOutputs.data(),
                                   static_cast<uint32_t>(meshOutputs.size()),
                                   hasGs ? meshPrimOmap : nullptr,
                                   nullptr,
                                   key,
                                   error,
                                   disableHwCbufs);
        if (!fs) {
            return NO;
        }
        BOOL ok = [self storeCompiledResult:fs key:key name:descriptor.fragmentFunction.name error:error];
        nvair_result_destroy(fs);
        if (!ok) {
            return NO;
        }
    }
    return YES;
}

- (BOOL)addMeshRenderPipelineFunctionsWithDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                               error:(NSError *_Nullable *_Nullable)error {
    return [self addMeshRenderPipelineFunctionsWithDescriptor:descriptor options:0u error:error];
}

- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                             options:(NSUInteger)options
                                               error:(NSError *_Nullable *_Nullable)error {
    (void)descriptor;
    (void)options;
    if (error) {
        *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                     code:MTLBinaryArchiveErrorCompilationFailure
                                 userInfo:@{NSLocalizedDescriptionKey : @"Tile render pipelines are not supported"}];
    }
    return NO;
}

- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                               error:(NSError *_Nullable *_Nullable)error {
    return [self addTileRenderPipelineFunctionsWithDescriptor:descriptor options:0u error:error];
}

- (BOOL)addFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                          library:(id<MTLLibrary>)library
                            error:(NSError *_Nullable *_Nullable)error {
    if (!descriptor.name.length || library.device != self.device) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorCompilationFailure
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid function descriptor or library"}];
        }
        return NO;
    }
    id<MTLFunction> fn = nil;
    if ([library isKindOfClass:[NVMTLLibrary class]]) {
        fn = [library newFunctionWithName:descriptor.name constantValues:descriptor.constantValues error:error];
    } else if ([library respondsToSelector:@selector(newFunctionWithDescriptor:destinationArchive:error:)]) {
        fn = [static_cast<id<NVMTLLibraryArchiveSPI>>(library) newFunctionWithDescriptor:descriptor
                                                                      destinationArchive:self
                                                                                   error:error];
    } else {
        if (error)
            *error = linkedFunctionError(@"Library cannot create archived functions");
        return NO;
    }
    if (!fn)
        return NO;
    if (fn.functionType == MTLFunctionTypeVisible || fn.functionType == MTLFunctionTypeIntersection) {
        NSError *failure = compileLinkedFunction(static_cast<NVMTLDevice *>(self.device), fn, descriptor, self);
        if (error)
            *error = failure;
        return failure == nil;
    }
    if (descriptor.options & MTLFunctionOptionCompileToBinary) {
        if (error)
            *error = linkedFunctionError(@"Binary compilation requires a visible or intersection function");
        return NO;
    }
    if (fn.functionType == MTLFunctionTypeKernel) {
        MTLComputePipelineDescriptor *compute = [[MTLComputePipelineDescriptor alloc] init];
        compute.computeFunction = fn;
        compute.binaryArchives = descriptor.binaryArchives;
        return [self addComputePipelineFunctionsWithDescriptor:compute error:error];
    }
    uint8_t key[kNVMTLCacheKeyBytes] {};
    NVAirShaderResult *res = compileFunctionToAir(static_cast<NVMTLDevice *>(self.device),
                                                  fn,
                                                  nil,
                                                  nil,
                                                  descriptor.binaryArchives,
                                                  MTLPipelineOptionNone,
                                                  0u,
                                                  nullptr,
                                                  key,
                                                  error);
    if (!res) {
        return NO;
    }
    BOOL ok = [self storeCompiledResult:res key:key name:descriptor.name error:error];
    nvair_result_destroy(res);
    return ok;
}

@end

typedef struct {
    uint32_t first;
    uint32_t second;
} NVMTLCacheStats;

@implementation NVMTLCompiler {
    __weak NVMTLDevice *_nvDevice;
    std::atomic<uint64_t> _compilerFlags;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device {
    self = [super init];
    if (self) {
        _nvDevice = device;
    }
    return self;
}

- (uint64_t)compilerFlags {
    return _compilerFlags.load(std::memory_order_relaxed);
}
- (nullable NSString *)pluginPath {
    return nil;
}
- (void *)getShaderCacheKeys {
    return nullptr;
}
- (void)allowLibrariesFromOtherPlatforms {
    static constexpr uint64_t kAllowLibrariesFromOtherPlatforms = 1ull << 7;
    _compilerFlags.fetch_or(kAllowLibrariesFromOtherPlatforms, std::memory_order_relaxed);
}
- (void)unloadShaderCaches {
}
- (NVMTLCacheStats)pipelineCacheStats {
    return {};
}
- (NVMTLCacheStats)libraryCacheStats {
    return {};
}

- (BOOL)addComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                     destinationBinaryArchive:(id<MTLBinaryArchive>)archive
                                      options:(NSUInteger)options
                                        error:(NSError *_Nullable *_Nullable)error {
    if (!archive || ![archive isKindOfClass:[NVMTLBinaryArchive class]]) {
        return NO;
    }
    return [static_cast<NVMTLBinaryArchive *>(archive) addComputePipelineFunctionsWithDescriptor:descriptor
                                                                                         options:options
                                                                                           error:error];
}

- (BOOL)addRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                    destinationBinaryArchive:(id<MTLBinaryArchive>)archive
                                     options:(NSUInteger)options
                                       error:(NSError *_Nullable *_Nullable)error {
    if (!archive || ![archive isKindOfClass:[NVMTLBinaryArchive class]]) {
        return NO;
    }
    return [static_cast<NVMTLBinaryArchive *>(archive) addRenderPipelineFunctionsWithDescriptor:descriptor
                                                                                        options:options
                                                                                          error:error];
}

- (BOOL)addMeshRenderPipelineStateWithDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                        destinationBinaryArchive:(id<MTLBinaryArchive>)archive
                                         options:(NSUInteger)options
                                           error:(NSError *_Nullable *_Nullable)error {
    if (!archive || ![archive isKindOfClass:[NVMTLBinaryArchive class]]) {
        return NO;
    }
    return [static_cast<NVMTLBinaryArchive *>(archive) addMeshRenderPipelineFunctionsWithDescriptor:descriptor
                                                                                            options:options
                                                                                              error:error];
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                  options:(MTLPipelineOption)options
                               reflection:(MTLAutoreleasedComputePipelineReflection *_Nullable)reflection
                                    error:(NSError *_Nullable *_Nullable)error
                        completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    NVMTLDevice *dev = _nvDevice;
    MTLComputePipelineReflection *refl = nil;
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        dev ? [dev newComputePipelineStateWithDescriptor:descriptor options:options reflection:&refl error:&err] : nil;
    if (reflection)
        *reflection = refl;
    if (error)
        *error = err;
    if (completionHandler) {
        completionHandler(pso, refl, err);
        return nil;
    }
    return pso;
}

- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                 options:(MTLPipelineOption)options
                              reflection:(MTLAutoreleasedRenderPipelineReflection *_Nullable)reflection
                                   error:(NSError *_Nullable *_Nullable)error
                       completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    NVMTLDevice *dev = _nvDevice;
    MTLRenderPipelineReflection *refl = nil;
    NSError *err = nil;
    id<MTLRenderPipelineState> pso =
        dev ? [dev newRenderPipelineStateWithDescriptor:descriptor options:options reflection:&refl error:&err] : nil;
    if (reflection)
        *reflection = refl;
    if (error)
        *error = err;
    if (completionHandler) {
        completionHandler(pso, refl, err);
        return nil;
    }
    return pso;
}

- (void)newPrecompiledComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                 options:(MTLPipelineOption)options
                                           pipelineCache:(nullable id)pipelineCache
                                       completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)
                                                             completionHandler {
    (void)pipelineCache;
    NVMTLDevice *dev = _nvDevice;
    if (dev) {
        [dev newComputePipelineStateWithDescriptor:descriptor options:options completionHandler:completionHandler];
    } else if (completionHandler) {
        completionHandler(nil, nil, nil);
    }
}

- (void)newPrecompiledRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                options:(MTLPipelineOption)options
                                          pipelineCache:(nullable id)pipelineCache
                                      completionHandler:
                                          (MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    (void)pipelineCache;
    NVMTLDevice *dev = _nvDevice;
    if (dev) {
        [dev newRenderPipelineStateWithDescriptor:descriptor options:options completionHandler:completionHandler];
    } else if (completionHandler) {
        completionHandler(nil, nil, nil);
    }
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
               pipelineLibrary:(nullable id)pipelineLibrary
                binaryArchives:(nullable NSArray *)binaryArchives
                  compilerTask:(nullable id)compilerTask
             completionHandler:(void (^)(uint64_t status, dispatch_data_t _Nullable data, NSString *_Nullable error))
                                   completionHandler {
    (void)sync;
    (void)pipelineLibrary;
    (void)binaryArchives;
    (void)compilerTask;
    if (!completionHandler) {
        return;
    }
    NSString *error = nil;
    dispatch_data_t data = functionReflectionData(function, options, &error);
    if (error) {
        os_log_error(OS_LOG_DEFAULT, "NVMTL: %{public}@ for function %{private}@", error, function.name);
        completionHandler(1ull, data, error);
    } else if (data) {
        completionHandler(0ull, data, nil);
    } else {
        completionHandler(1ull, nil, @"Function has no reflection metadata");
    }
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
               pipelineLibrary:(nullable id)pipelineLibrary
                binaryArchives:(nullable NSArray *)binaryArchives
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:pipelineLibrary
                  binaryArchives:binaryArchives
                    compilerTask:nil
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
                binaryArchives:(nullable NSArray *)binaryArchives
                  compilerTask:(nullable id)compilerTask
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:nil
                  binaryArchives:binaryArchives
                    compilerTask:compilerTask
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
                binaryArchives:(nullable NSArray *)binaryArchives
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:nil
                  binaryArchives:binaryArchives
                    compilerTask:nil
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
               pipelineLibrary:(nullable id)pipelineLibrary
                  compilerTask:(nullable id)compilerTask
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:pipelineLibrary
                  binaryArchives:nil
                    compilerTask:compilerTask
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
               pipelineLibrary:(nullable id)pipelineLibrary
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:pipelineLibrary
                  binaryArchives:nil
                    compilerTask:nil
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
                  compilerTask:(nullable id)compilerTask
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:nil
                  binaryArchives:nil
                    compilerTask:compilerTask
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                          sync:(BOOL)sync
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:sync
                 pipelineLibrary:nil
                  binaryArchives:nil
                    compilerTask:nil
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
                  compilerTask:(nullable id)compilerTask
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:NO
                 pipelineLibrary:nil
                  binaryArchives:nil
                    compilerTask:compilerTask
               completionHandler:completionHandler];
}

- (void)reflectionWithFunction:(id<MTLFunction>)function
                       options:(NSUInteger)options
             completionHandler:(void (^)(uint64_t, dispatch_data_t _Nullable, NSString *_Nullable))completionHandler {
    [self reflectionWithFunction:function
                         options:options
                            sync:NO
                 pipelineLibrary:nil
                  binaryArchives:nil
                    compilerTask:nil
               completionHandler:completionHandler];
}

@end
