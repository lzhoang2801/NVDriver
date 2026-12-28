//
// NVMTLReflection.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "NVMTLReflection.hpp"
#include "nvair2nir/binding_types.hpp"
#import <objc/message.h>

#include <algorithm>
#include <dlfcn.h>
#include <mutex>
#include <string_view>
#include <vector>

NSData *extractNSDataFromBitcodeObj(id obj) {
    if (!obj) {
        return nil;
    }
    if ([obj isKindOfClass:[NSData class]]) {
        return static_cast<NSData *>(obj);
    }
    if (![obj conformsToProtocol:@protocol(OS_dispatch_data)]) {
        return nil;
    }
    dispatch_data_t dd = static_cast<dispatch_data_t>(obj);
    size_t total = dispatch_data_get_size(dd);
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

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wdeprecated-implementations"

// Matches MTLComputePipelineReflectionInternal::_flags bit layout.
static constexpr uint64_t kNVMTLComputeUsageKernelRegSpill = (1ull << 0);
static constexpr uint64_t kNVMTLComputeUsageTgBarrier = (1ull << 1);

@interface NVMTLReflectionStructType : MTLStructType
@end

@implementation NVMTLReflectionStructType
- (MTLDataType)dataType {
    return MTLDataTypeStruct;
}
- (NSArray<MTLStructMember *> *)members {
    return @[];
}
- (nullable MTLStructMember *)memberByName:(NSString *)name {
    return nil;
}
@end

@interface NVMTLReflectionPointerType : MTLPointerType
- (instancetype)initWithAccess:(MTLBindingAccess)access
                   elementType:(MTLDataType)elementType
                     alignment:(NSUInteger)alignment
                      dataSize:(NSUInteger)dataSize
              isConstantBuffer:(BOOL)isConstantBuffer
       elementIsArgumentBuffer:(BOOL)elementIsArgumentBuffer;
@end

@implementation NVMTLReflectionPointerType {
    MTLBindingAccess _access;
    NSUInteger _alignment;
    NSUInteger _dataSize;
    BOOL _isConstantBuffer;
    BOOL _elementIsArgumentBuffer;
    MTLDataType _elementType;
    MTLStructType *_elemStruct;
}

- (instancetype)initWithAccess:(MTLBindingAccess)access
                   elementType:(MTLDataType)elementType
                     alignment:(NSUInteger)alignment
                      dataSize:(NSUInteger)dataSize
              isConstantBuffer:(BOOL)isConstantBuffer
       elementIsArgumentBuffer:(BOOL)elementIsArgumentBuffer {
    self = [super init];
    if (!self) {
        return nil;
    }
    _access = access;
    _alignment = alignment;
    _dataSize = dataSize;
    _isConstantBuffer = isConstantBuffer;
    _elementIsArgumentBuffer = elementIsArgumentBuffer;
    _elementType = elementType;
    if (elementType == MTLDataTypeStruct)
        _elemStruct = [[NVMTLReflectionStructType alloc] init];
    return self;
}

- (MTLDataType)dataType {
    return MTLDataTypePointer;
}
- (MTLDataType)elementType {
    return _elementType;
}
- (MTLBindingAccess)access {
    return _access;
}
- (NSUInteger)alignment {
    return _alignment;
}
- (NSUInteger)dataSize {
    return _dataSize;
}
- (BOOL)elementIsArgumentBuffer {
    return _elementIsArgumentBuffer;
}
- (BOOL)isConstantBuffer {
    return _isConstantBuffer;
}
- (nullable MTLStructType *)elementStructType {
    return _elemStruct;
}
- (nullable MTLArrayType *)elementArrayType {
    return nil;
}
- (nullable MTLType *)elementTypeDescription {
    return _elemStruct;
}
@end

@interface NVMTLReflectionTextureReferenceType : MTLTextureReferenceType
- (instancetype)initWithAccess:(MTLBindingAccess)access
               textureDataType:(MTLDataType)textureDataType
                   textureType:(MTLTextureType)textureType
                isDepthTexture:(BOOL)isDepthTexture;
@end

@implementation NVMTLReflectionTextureReferenceType {
    MTLBindingAccess _access;
    MTLDataType _textureDataType;
    MTLTextureType _textureType;
    BOOL _isDepthTexture;
}

- (instancetype)initWithAccess:(MTLBindingAccess)access
               textureDataType:(MTLDataType)textureDataType
                   textureType:(MTLTextureType)textureType
                isDepthTexture:(BOOL)isDepthTexture {
    self = [super init];
    if (!self) {
        return nil;
    }
    _access = access;
    _textureDataType = textureDataType;
    _textureType = textureType;
    _isDepthTexture = isDepthTexture;
    return self;
}

- (MTLDataType)dataType {
    return MTLDataTypeTexture;
}
- (MTLDataType)textureDataType {
    return _textureDataType;
}
- (MTLTextureType)textureType {
    return _textureType;
}
- (MTLBindingAccess)access {
    return _access;
}
- (BOOL)isDepthTexture {
    return _isDepthTexture;
}
@end

static MTLDataType parseMslScalarVectorMatrixType(std::string_view sv);
static bool parseMslTextureType(nvair::TextureType type, MTLTextureType &outTexType, MTLDataType &outDataType);

@interface NVMTLReflectionArgument
    : MTLArgument <MTLBinding, MTLBufferBinding, MTLTextureBinding, MTLThreadgroupBinding, MTLObjectPayloadBinding>
- (instancetype)initWithAirBinding:(const NVAirBinding &)binding device:(NVMTLDevice *)device;
- (instancetype)initInactiveBuffer:(NSUInteger)index;
@end

@implementation NVMTLReflectionArgument {
    NSString *_name;
    MTLBindingType _type;
    MTLBindingAccess _access;
    NSUInteger _index;
    NSUInteger _arrayLength;
    MTLDataType _bufferDataType;
    NSUInteger _bufferDataSize;
    NSUInteger _alignment;
    BOOL _inactive;
    MTLTextureType _textureType;
    BOOL _isDepthTexture;
    BOOL _isConstantBuffer;
    MTLDataType _textureDataType;
    NVMTLReflectionPointerType *_pointerType;
    NVMTLReflectionTextureReferenceType *_textureRefType;
}

- (instancetype)initWithAirBinding:(const NVAirBinding &)binding device:(NVMTLDevice *)device {
    self = [super init];
    if (!self) {
        return nil;
    }
    if (!nvair::valid_binding_type(binding))
        return nil;
    _name = binding.name[0] ? [NSString stringWithUTF8String:binding.name] : @"";
    _index = binding.slot;
    _arrayLength = binding.array_size;
    _bufferDataSize = binding.elem_size;
    _bufferDataType = MTLDataTypeStruct;
    _inactive = binding.unused;
    if (binding.kind != NVAIR_BINDING_TEXTURE)
        _alignment = binding.alignment;
    const auto element = nvair::binding_types[binding.data_type];
    switch (binding.kind) {
    case NVAIR_BINDING_TEXTURE: {
        _type = MTLBindingTypeTexture;
        _isDepthTexture = binding.texture.is_depth;
        const auto shape = nvair::texture_types[binding.texture.shape];
        parseMslTextureType(
            {shape.empty() ? "texture2d" : shape, element.empty() ? "float" : element}, _textureType, _textureDataType);
        break;
    }
    case NVAIR_BINDING_SAMPLER:
        _type = MTLBindingTypeSampler;
        break;
    case NVAIR_BINDING_VISIBLE_FUNCTION_TABLE:
        _type = MTLBindingTypeVisibleFunctionTable;
        break;
    case NVAIR_BINDING_INTERSECTION_FUNCTION_TABLE:
        _type = MTLBindingTypeIntersectionFunctionTable;
        break;
    case NVAIR_BINDING_PRIMITIVE_ACCELERATION_STRUCTURE:
        _type = MTLBindingTypePrimitiveAccelerationStructure;
        break;
    case NVAIR_BINDING_INSTANCE_ACCELERATION_STRUCTURE:
        _type = MTLBindingTypeInstanceAccelerationStructure;
        break;
    case NVAIR_BINDING_OBJECT_PAYLOAD:
        _type = MTLBindingTypeObjectPayload;
        break;
    case NVAIR_BINDING_THREADGROUP:
        _type = MTLBindingTypeThreadgroupMemory;
        break;
    case NVAIR_BINDING_BUFFER: {
        const auto type = parseMslScalarVectorMatrixType(element);
        if (type != MTLDataTypeNone || binding.data_type == nvair::void_binding_type)
            _bufferDataType = type;
        _type = MTLBindingTypeBuffer;
        break;
    }
    case NVAIR_BINDING_INDIRECT_BUFFER:
    default:
        _type = MTLBindingTypeBuffer;
        break;
    }
    switch (binding.access) {
    case NVAIR_ACCESS_WRITE:
        _access = MTLBindingAccessWriteOnly;
        break;
    case NVAIR_ACCESS_READ_WRITE:
        _access = MTLBindingAccessReadWrite;
        break;
    case NVAIR_ACCESS_READ:
    case NVAIR_ACCESS_SAMPLE:
    default:
        _access = MTLBindingAccessReadOnly;
        break;
    }
    if (_type == MTLBindingTypeBuffer) {
        _isConstantBuffer = binding.address_space == NVAIR_ADDRESS_SPACE_CONSTANT;
        if (_isConstantBuffer)
            _alignment = std::max(_alignment, device.minConstantBufferAlignmentBytes);
        _pointerType =
            [[NVMTLReflectionPointerType alloc] initWithAccess:_access
                                                   elementType:_bufferDataType
                                                     alignment:_alignment
                                                      dataSize:_bufferDataSize
                                              isConstantBuffer:_isConstantBuffer
                                       elementIsArgumentBuffer:binding.kind == NVAIR_BINDING_INDIRECT_BUFFER];
    } else if (_type == MTLBindingTypeTexture) {
        _textureRefType = [[NVMTLReflectionTextureReferenceType alloc] initWithAccess:_access
                                                                      textureDataType:_textureDataType
                                                                          textureType:_textureType
                                                                       isDepthTexture:_isDepthTexture];
    }
    return self;
}

- (instancetype)initInactiveBuffer:(NSUInteger)index {
    self = [super init];
    if (self) {
        _name = @"";
        _type = MTLBindingTypeBuffer;
        _access = MTLBindingAccessReadOnly;
        _index = index;
        _inactive = YES;
    }
    return self;
}

- (NSString *)name {
    return _name;
}
- (MTLBindingType)type {
    return _type;
}
- (MTLBindingAccess)access {
    return _access;
}
- (NSUInteger)index {
    return _index;
}
- (BOOL)isActive {
    return !_inactive;
}
- (BOOL)isUsed {
    return !_inactive;
}
- (BOOL)isArgument {
    return YES;
}
- (NSUInteger)arrayLength {
    return _arrayLength;
}
- (NSUInteger)bufferAlignment {
    return _alignment;
}
- (NSUInteger)bufferDataSize {
    return _bufferDataSize;
}
- (MTLDataType)bufferDataType {
    return _bufferDataType;
}
- (nullable MTLStructType *)bufferStructType {
    return _pointerType ? _pointerType.elementStructType : nil;
}
- (nullable MTLPointerType *)bufferPointerType {
    return _pointerType;
}
- (nullable MTLType *)dataTypeDescription {
    if (_pointerType) {
        return _pointerType;
    }
    return _textureRefType;
}
- (NSUInteger)objectPayloadAlignment {
    return _alignment;
}
- (NSUInteger)objectPayloadDataSize {
    return _bufferDataSize;
}
- (NSUInteger)threadgroupMemoryAlignment {
    return _alignment;
}
- (NSUInteger)threadgroupMemoryDataSize {
    return _bufferDataSize;
}
- (MTLTextureType)textureType {
    return _textureType;
}
- (MTLDataType)textureDataType {
    return _textureDataType;
}
- (BOOL)isDepthTexture {
    return _isDepthTexture;
}
- (BOOL)isConstantBuffer {
    return _isConstantBuffer;
}
@end

@interface NVMTLComputePipelineReflectionImpl : MTLComputePipelineReflection
- (instancetype)initWithArguments:(NSArray<MTLArgument *> *)arguments usageFlags:(uint64_t)usageFlags;
- (instancetype)initWithArguments:(NSArray<MTLArgument *> *)arguments
                       usageFlags:(uint64_t)usageFlags
                 pluginReturnData:(nullable NSData *)pluginReturnData;
@end

@implementation NVMTLComputePipelineReflectionImpl {
    NSArray<MTLArgument *> *_arguments;
    NSData *_pluginReturnData;
    uint64_t _usageFlags;
}

- (instancetype)initWithArguments:(NSArray<MTLArgument *> *)arguments usageFlags:(uint64_t)usageFlags {
    return [self initWithArguments:arguments usageFlags:usageFlags pluginReturnData:nil];
}

- (instancetype)initWithArguments:(NSArray<MTLArgument *> *)arguments
                       usageFlags:(uint64_t)usageFlags
                 pluginReturnData:(nullable NSData *)pluginReturnData {
    self = [super init];
    if (!self) {
        return nil;
    }
    _arguments = arguments ? [arguments copy] : @[];
    _pluginReturnData = [pluginReturnData copy];
    _usageFlags = usageFlags;
    return self;
}

- (NSArray<MTLArgument *> *)arguments {
    return _arguments;
}
- (NSArray<id<MTLBinding>> *)bindings {
    return static_cast<NSArray<id<MTLBinding>> *>(_arguments);
}
- (nullable NSDictionary *)performanceStatistics {
    return nil;
}
- (nullable NSData *)pluginReturnData {
    return _pluginReturnData;
}
- (uint64_t)usageFlags {
    return _usageFlags;
}
@end

@implementation NVMTLRenderPipelineReflectionImpl {
    NSArray<MTLArgument *> *_vertexArguments;
    NSArray<MTLArgument *> *_fragmentArguments;
    NSArray<MTLArgument *> *_objectArguments;
    NSArray<MTLArgument *> *_meshArguments;
    uint64_t _usageFlags;
}

- (instancetype)initWithVertexArguments:(nullable NSArray<MTLArgument *> *)vertexArgs
                      fragmentArguments:(nullable NSArray<MTLArgument *> *)fragmentArgs
                        objectArguments:(nullable NSArray<MTLArgument *> *)objectArgs
                          meshArguments:(nullable NSArray<MTLArgument *> *)meshArgs
                             usageFlags:(uint64_t)usageFlags {
    self = [super init];
    if (!self) {
        return nil;
    }
    _vertexArguments = [vertexArgs copy] ?: @[];
    _fragmentArguments = [fragmentArgs copy] ?: @[];
    _objectArguments = [objectArgs copy] ?: @[];
    _meshArguments = [meshArgs copy] ?: @[];
    _usageFlags = usageFlags;
    return self;
}

- (NSArray<MTLArgument *> *)vertexArguments {
    return _vertexArguments;
}
- (NSArray<MTLArgument *> *)fragmentArguments {
    return _fragmentArguments;
}
- (NSArray<id<MTLBinding>> *)vertexBindings {
    return static_cast<NSArray<id<MTLBinding>> *>(_vertexArguments);
}
- (NSArray<id<MTLBinding>> *)fragmentBindings {
    return static_cast<NSArray<id<MTLBinding>> *>(_fragmentArguments);
}
- (NSArray<MTLArgument *> *)tileArguments {
    return @[];
}
- (NSArray<id<MTLBinding>> *)tileBindings {
    return @[];
}
- (NSArray<MTLArgument *> *)objectArguments {
    return _objectArguments;
}
- (NSArray<MTLArgument *> *)meshArguments {
    return _meshArguments;
}
- (NSArray<id<MTLBinding>> *)objectBindings {
    return static_cast<NSArray<id<MTLBinding>> *>(_objectArguments);
}
- (NSArray<id<MTLBinding>> *)meshBindings {
    return static_cast<NSArray<id<MTLBinding>> *>(_meshArguments);
}
- (nullable id)imageBlockDataReturn {
    return nil;
}
- (nullable NSDictionary *)performanceStatistics {
    return nil;
}
- (nullable NSData *)vertexPluginReturnData {
    return nil;
}
- (nullable NSData *)fragmentPluginReturnData {
    return nil;
}
- (uint64_t)usageFlags {
    return _usageFlags;
}
@end

NSArray<MTLArgument *> *buildArgumentsFromAirReflection(NVMTLDevice *device,
                                                        const NVAirReflection *refl) NS_RETURNS_RETAINED {
    if (!refl || refl->num_bindings == 0u) {
        return @[];
    }
    const uint32_t n = (refl->num_bindings <= NVAIR_MAX_BINDINGS) ? refl->num_bindings : NVAIR_MAX_BINDINGS;
    NSMutableArray<NVMTLReflectionArgument *> *args = [[NSMutableArray alloc] initWithCapacity:n];
    for (uint32_t i = 0u; i < n; ++i) {
        NVMTLReflectionArgument *arg = [[NVMTLReflectionArgument alloc] initWithAirBinding:refl->bindings[i]
                                                                                    device:device];
        if (!arg)
            return nil;
        [args addObject:arg];
    }
    return args;
}

static uint64_t computeUsageFlags(const NVAirShaderResult &result) {
    return (result.slm_size ? kNVMTLComputeUsageKernelRegSpill : 0ull) |
           (result.num_control_barriers ? kNVMTLComputeUsageTgBarrier : 0ull);
}

MTLComputePipelineReflection *computeReflectionFromAir(NVMTLDevice *device,
                                                       const NVAirShaderResult &result) NS_RETURNS_RETAINED {
    return [[NVMTLComputePipelineReflectionImpl alloc]
        initWithArguments:buildArgumentsFromAirReflection(device, &result.reflection)
               usageFlags:computeUsageFlags(result)];
}

static NSData *openCLMetadata(id<MTLFunction> function,
                              const NVAirReflection &refl,
                              NSUInteger count) NS_RETURNS_RETAINED;

MTLComputePipelineReflection *openCLReflection(NVMTLDevice *device,
                                               id<MTLFunction> function,
                                               const NVAirShaderResult &result) NS_RETURNS_RETAINED {
    const auto &refl = result.reflection;
    if (!refl.num_bindings || refl.num_bindings > NVAIR_MAX_BINDINGS) {
        return nil;
    }
    // The queue indexes these entries even when printf or image metadata are inactive.
    NSMutableArray<MTLArgument *> *args = [[NSMutableArray alloc] initWithCapacity:refl.num_bindings + 2];
    for (NSUInteger slot = 0; slot < NVAIR_CL_USER_BUFFER_BASE; ++slot) {
        [args addObject:[[NVMTLReflectionArgument alloc] initInactiveBuffer:slot]];
    }
    for (uint32_t i = 0; i < refl.num_bindings; ++i) {
        const auto &binding = refl.bindings[i];
        NVMTLReflectionArgument *arg = [[NVMTLReflectionArgument alloc] initWithAirBinding:binding device:device];
        if (!arg)
            return nil;
        if (binding.kind == NVAIR_BINDING_BUFFER && binding.slot < NVAIR_CL_USER_BUFFER_BASE) {
            args[binding.slot] = arg;
        } else {
            [args addObject:arg];
        }
    }
    NSData *metadata = openCLMetadata(function, refl, args.count - NVAIR_CL_USER_BUFFER_BASE);
    return [[NVMTLComputePipelineReflectionImpl alloc] initWithArguments:args
                                                              usageFlags:computeUsageFlags(result)
                                                        pluginReturnData:metadata];
}

#pragma clang diagnostic pop

@interface MTLComputePipelineReflection (NVMTLSerializedReflection)
- (nullable instancetype)initWithSerializedData:(dispatch_data_t)data
                                         device:(NVMTLDevice *)device
                                        options:(MTLPipelineOption)options
                                          flags:(uint64_t)flags;
@end

@interface MTLRenderPipelineReflection (NVMTLSerializedReflection)
- (nullable instancetype)initWithVertexData:(dispatch_data_t)vertexData
                               fragmentData:(nullable dispatch_data_t)fragmentData
                 serializedVertexDescriptor:(nullable dispatch_data_t)descriptor
                                     device:(NVMTLDevice *)device
                                    options:(MTLPipelineOption)options
                                      flags:(uint64_t)flags;
@end

// Metal indexes unverified FlatBuffer tables before it can report a reflection error.
struct NVMTLAirReflectionHeader {
    const uint8_t *bytes;
    size_t size;

    template <typename T> T read(size_t offset) const {
        T value {};
        if (offset <= size && sizeof(T) <= size - offset) {
            memcpy(&value, bytes + offset, sizeof(value));
        }
        return value;
    }

    size_t vtable(size_t object) const {
        if (object < 8 || object > size - 4) {
            return 0;
        }
        // FlatBuffers can share a vtable on either side of the object.
        const size_t table = object - read<int32_t>(object);
        const size_t extent = read<uint16_t>(table);
        if (table < 8 || table > size || extent < 4 || extent > size - table || extent % 2) {
            return 0;
        }
        const size_t length = read<uint16_t>(table + 2);
        if (length < 4 || length > size - object) {
            return 0;
        }
        for (size_t i = 4; i < extent; i += 2) {
            const size_t entry = read<uint16_t>(table + i);
            if (entry && (entry < 4 || entry >= length)) {
                return 0;
            }
        }
        return table;
    }

    size_t field(size_t object, size_t index, size_t width = sizeof(uint32_t)) const {
        size_t table = vtable(object);
        if (!table || read<uint16_t>(table) < 6 + 2 * index) {
            return 0;
        }
        const size_t length = read<uint16_t>(table + 2);
        const size_t offset = read<uint16_t>(table + 4 + 2 * index);
        return offset && offset + width <= length ? object + offset : 0;
    }

    size_t target(size_t offset) const {
        const size_t delta = read<uint32_t>(offset);
        return offset && delta >= 4 && offset + delta <= size - 4 ? offset + delta : 0;
    }

    static size_t functionField(MTLFunctionType stage) {
        return stage == MTLFunctionTypeVertex ? 5 : stage == MTLFunctionTypeFragment ? 2 : 4;
    }

    static uint32_t functionKind(MTLFunctionType stage) {
        return stage == MTLFunctionTypeVertex ? 3 : stage == MTLFunctionTypeFragment ? 1 : 2;
    }

    bool valid(MTLFunctionType stage) const {
        if (size < 8 || memcmp(bytes + 4, "AIRR", 4) != 0) {
            return false;
        }
        const size_t root = read<uint32_t>(0);
        const size_t nodes = target(field(root, 1));
        const size_t count = read<uint32_t>(nodes);
        if (!nodes || !count || count > (size - nodes - 4) / 4) {
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            if (!target(field(target(nodes + 4 + i * 4), 1))) {
                return false;
            }
        }
        if (stage != MTLFunctionTypeVertex && stage != MTLFunctionTypeFragment && stage != MTLFunctionTypeKernel) {
            return true;
        }
        const size_t stageField = functionField(stage);
        const size_t functions = target(field(root, stageField));
        const size_t numFunctions = read<uint32_t>(functions);
        const size_t index = read<uint32_t>(functions + 4);
        if (!functions || !numFunctions || numFunctions > (size - functions - 4) / 4 || index >= count) {
            return false;
        }
        const size_t node = target(nodes + 4 + index * 4);
        const size_t type = field(node, 0);
        if (!type || read<uint32_t>(type) != functionKind(stage)) {
            return false;
        }
        const size_t function = target(field(node, 1));
        const size_t arguments = field(function, 2);
        if (arguments) {
            const size_t ids = target(arguments);
            const size_t numArgs = read<uint32_t>(ids);
            if (!ids || numArgs > (size - ids - 4) / 4) {
                return false;
            }
            for (size_t i = 0; i < numArgs; ++i) {
                if (read<uint32_t>(ids + 4 + i * 4) >= count) {
                    return false;
                }
            }
        }
        const size_t name = target(field(function, 0));
        const size_t length = read<uint32_t>(name);
        return name && length < size - name - 4 && bytes[name + 4 + length] == 0;
    }
};

static bool unwrapAirrPayload(const uint8_t *&bytes, size_t &size, MTLFunctionType stage) {
    if (!bytes || size < sizeof(uint64_t)) {
        return false;
    }
    uint64_t magic;
    memcpy(&magic, bytes, sizeof(magic));
    constexpr uint64_t kCompilerOutputMagic = 0x8ef13c710ull;
    if (magic == kCompilerOutputMagic) {
        // Compiler output holds four offset/length pairs, including the optional plug-in payload.
        uint64_t header[10];
        if (size < sizeof(header)) {
            return false;
        }
        memcpy(header, bytes, sizeof(header));
        for (size_t i = 2; i < 10; i += 2) {
            if (header[i + 1] && (header[i] < sizeof(header) || header[i] > size || header[i + 1] > size - header[i])) {
                return false;
            }
        }
        if (header[5] && !NVMTLAirReflectionHeader {bytes + header[4], header[5]}.valid(stage)) {
            return false;
        }
        const size_t slot = header[7] ? 6 : 2;
        if (!header[slot + 1]) {
            return false;
        }
        bytes += header[slot];
        size = header[slot + 1];
    } else if (memcmp(bytes, "MTLREFHV", 8) == 0) {
        // The older envelope packs sections consecutively after five lengths.
        uint64_t header[7];
        if (size < sizeof(header)) {
            return false;
        }
        memcpy(header, bytes, sizeof(header));
        size_t remaining = size - sizeof(header);
        for (size_t i = 2; i < 7; ++i) {
            if (header[i] > remaining) {
                return false;
            }
            remaining -= header[i];
        }
        const size_t emulation = sizeof(header) + header[2] + header[4];
        if (header[5] && !NVMTLAirReflectionHeader {bytes + emulation, header[5]}.valid(stage)) {
            return false;
        }
        bytes += sizeof(header) + (header[4] ? header[2] + header[3] : 0);
        size = header[4] ? header[4] : header[2];
    }
    return NVMTLAirReflectionHeader {bytes, size}.valid(stage);
}

static dispatch_data_t validatedReflectionData(id data, MTLFunctionType stage) {
    dispatch_data_t serialized = nil;
    if ([data conformsToProtocol:@protocol(OS_dispatch_data)]) {
        serialized = static_cast<dispatch_data_t>(data);
    } else if ([data isKindOfClass:[NSData class]]) {
        NSData *buffer = static_cast<NSData *>(data);
        serialized = dispatch_data_create(buffer.bytes, buffer.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    }
    if (!serialized || dispatch_data_get_size(serialized) < sizeof(uint64_t)) {
        return nil;
    }

    const void *base = nullptr;
    size_t size = 0;
    dispatch_data_t mapped = dispatch_data_create_map(serialized, &base, &size);
    if (!mapped || !base || size < sizeof(uint64_t)) {
        return nil;
    }
    const auto *bytes = static_cast<const uint8_t *>(base);
    return unwrapAirrPayload(bytes, size, stage) ? mapped : nil;
}

static MTLDataType parseMslScalarVectorMatrixType(std::string_view sv) {
    while (!sv.empty() && sv.front() == ' ') {
        sv.remove_prefix(1u);
    }
    if (sv.rfind("packed_", 0u) == 0u) {
        sv.remove_prefix(7u);
    }
    if (@available(macOS 14.0, *)) {
        if (sv == "bfloat")
            return MTLDataTypeBFloat;
        if (sv == "bfloat2")
            return MTLDataTypeBFloat2;
        if (sv == "bfloat3")
            return MTLDataTypeBFloat3;
        if (sv == "bfloat4")
            return MTLDataTypeBFloat4;
    }
    struct TypeEntry {
        std::string_view name;
        MTLDataType type;
    };
    static constexpr TypeEntry kTypes[] {
        {"bool", MTLDataTypeBool},         {"bool2", MTLDataTypeBool2},        {"bool3", MTLDataTypeBool3},
        {"bool4", MTLDataTypeBool4},       {"char", MTLDataTypeChar},          {"char2", MTLDataTypeChar2},
        {"char3", MTLDataTypeChar3},       {"char4", MTLDataTypeChar4},        {"uchar", MTLDataTypeUChar},
        {"uchar2", MTLDataTypeUChar2},     {"uchar3", MTLDataTypeUChar3},      {"uchar4", MTLDataTypeUChar4},
        {"short", MTLDataTypeShort},       {"short2", MTLDataTypeShort2},      {"short3", MTLDataTypeShort3},
        {"short4", MTLDataTypeShort4},     {"ushort", MTLDataTypeUShort},      {"ushort2", MTLDataTypeUShort2},
        {"ushort3", MTLDataTypeUShort3},   {"ushort4", MTLDataTypeUShort4},    {"int", MTLDataTypeInt},
        {"int2", MTLDataTypeInt2},         {"int3", MTLDataTypeInt3},          {"int4", MTLDataTypeInt4},
        {"uint", MTLDataTypeUInt},         {"uint2", MTLDataTypeUInt2},        {"uint3", MTLDataTypeUInt3},
        {"uint4", MTLDataTypeUInt4},       {"long", MTLDataTypeLong},          {"long2", MTLDataTypeLong2},
        {"long3", MTLDataTypeLong3},       {"long4", MTLDataTypeLong4},        {"ulong", MTLDataTypeULong},
        {"ulong2", MTLDataTypeULong2},     {"ulong3", MTLDataTypeULong3},      {"ulong4", MTLDataTypeULong4},
        {"half", MTLDataTypeHalf},         {"half2", MTLDataTypeHalf2},        {"half3", MTLDataTypeHalf3},
        {"half4", MTLDataTypeHalf4},       {"half2x2", MTLDataTypeHalf2x2},    {"half2x3", MTLDataTypeHalf2x3},
        {"half2x4", MTLDataTypeHalf2x4},   {"half3x2", MTLDataTypeHalf3x2},    {"half3x3", MTLDataTypeHalf3x3},
        {"half3x4", MTLDataTypeHalf3x4},   {"half4x2", MTLDataTypeHalf4x2},    {"half4x3", MTLDataTypeHalf4x3},
        {"half4x4", MTLDataTypeHalf4x4},   {"float", MTLDataTypeFloat},        {"float2", MTLDataTypeFloat2},
        {"float3", MTLDataTypeFloat3},     {"float4", MTLDataTypeFloat4},      {"float2x2", MTLDataTypeFloat2x2},
        {"float2x3", MTLDataTypeFloat2x3}, {"float2x4", MTLDataTypeFloat2x4},  {"float3x2", MTLDataTypeFloat3x2},
        {"float3x3", MTLDataTypeFloat3x3}, {"float3x4", MTLDataTypeFloat3x4},  {"float4x2", MTLDataTypeFloat4x2},
        {"float4x3", MTLDataTypeFloat4x3}, {"float4x4", MTLDataTypeFloat4x4},  {"rgba8unorm", MTLDataTypeFloat4},
        {"rgba8snorm", MTLDataTypeFloat4}, {"rgba16unorm", MTLDataTypeFloat4}, {"rgba16snorm", MTLDataTypeFloat4},
        {"rg8unorm", MTLDataTypeFloat4},   {"rg8snorm", MTLDataTypeFloat4},    {"rg16unorm", MTLDataTypeFloat4},
        {"rg16snorm", MTLDataTypeFloat4},  {"r8unorm", MTLDataTypeFloat4},     {"r8snorm", MTLDataTypeFloat4},
        {"r16unorm", MTLDataTypeFloat4},   {"r16snorm", MTLDataTypeFloat4},
    };
    for (const TypeEntry &e : kTypes) {
        if (sv == e.name) {
            return e.type;
        }
    }
    return MTLDataTypeNone;
}

static bool parseMslTextureType(nvair::TextureType type, MTLTextureType &outTexType, MTLDataType &outDataType) {
    const auto [base, element] = type;
    if (base == "texture1d") {
        outTexType = MTLTextureType1D;
    } else if (base == "texture1d_array") {
        outTexType = MTLTextureType1DArray;
    } else if (base == "texture2d" || base == "depth2d") {
        outTexType = MTLTextureType2D;
    } else if (base == "texture2d_array" || base == "depth2d_array") {
        outTexType = MTLTextureType2DArray;
    } else if (base == "texture2d_ms" || base == "depth2d_ms") {
        outTexType = MTLTextureType2DMultisample;
    } else if (base == "texture2d_ms_array" || base == "depth2d_ms_array") {
        outTexType = MTLTextureType2DMultisampleArray;
    } else if (base == "texture3d") {
        outTexType = MTLTextureType3D;
    } else if (base == "texturecube" || base == "depthcube") {
        outTexType = MTLTextureTypeCube;
    } else if (base == "texturecube_array" || base == "depthcube_array") {
        outTexType = MTLTextureTypeCubeArray;
    } else if (base == "texture_buffer") {
        outTexType = MTLTextureTypeTextureBuffer;
    } else {
        return false;
    }
    if (element == "unknown") {
        outDataType = MTLDataTypeNone;
        return true;
    }
    outDataType = parseMslScalarVectorMatrixType(element);
    return outDataType != MTLDataTypeNone;
}

static MTLBindingAccess airrAccessToMetal(uint8_t acc) {
    if (acc == NVAIR_ACCESS_WRITE) {
        return MTLBindingAccessWriteOnly;
    }
    if (acc == NVAIR_ACCESS_READ_WRITE) {
        return MTLBindingAccessReadWrite;
    }
    return MTLBindingAccessReadOnly;
}

static NSString *airrReadString(const NVMTLAirReflectionHeader &h, size_t obj, size_t fieldIdx) {
    const size_t f = h.field(obj, fieldIdx);
    if (!f) {
        return @"";
    }
    const size_t strObj = h.target(f);
    if (!strObj) {
        return nil;
    }
    const uint32_t len = h.read<uint32_t>(strObj);
    if (len >= h.size - strObj - 4u || h.bytes[strObj + 4u + len] != 0u) {
        return nil;
    }
    return [[NSString alloc] initWithBytes:h.bytes + strObj + 4u length:len encoding:NSUTF8StringEncoding];
}

enum class AirrNodeKind : uint32_t {
    Buffer = 0x40000,
    Sampler = 0x40001,
    Texture = 0x40002,
    Value = 0x40003,
    ArgumentBuffer = 0x40004,
    Constant = 0x40005,
    KernelInput = 0x41000,
    VertexInput = 0x42000,
    FragmentInput = 0x43000,
    Struct = 0x80001,
};

enum class LegacyBinding : uint32_t {
    ConstantBuffer = 1,
    Buffer = 2,
    Threadgroup = 3,
    Texture = 4,
    Sampler = 5,
    Constant = 8,
    Value = 14,
};

struct LegacyReflectionWriter {
    static constexpr unsigned kMaxStructDepth = 16;
    static constexpr uint32_t kVersion = 1u << 16;
    static constexpr uint32_t kIndirectArgument = 57;
    static constexpr uint32_t kAccessShift = 5;
    static constexpr uint32_t kActive = 1u << 9;
    static constexpr uint32_t kDepthTexture = 1u << 16;

    const NVMTLAirReflectionHeader &h;
    size_t nodes;
    std::vector<uint32_t> spans;
    NSMutableData *output = [[NSMutableData alloc] init];

    struct Node {
        AirrNodeKind kind;
        size_t payload;
    };

    Node node(uint32_t index) const {
        if (index >= spans.size()) {
            return {};
        }
        size_t n = h.target(nodes + sizeof(uint32_t) * (1u + index));
        size_t kind = h.field(n, 0);
        return kind ? Node {h.read<AirrNodeKind>(kind), h.target(h.field(n, 1))} : Node {};
    }

    uint32_t value(size_t obj, size_t index, uint32_t fallback = 0) const {
        size_t f = h.field(obj, index);
        return f ? h.read<uint32_t>(f) : fallback;
    }

    uint8_t byte(size_t obj, size_t index) const {
        size_t f = h.field(obj, index, sizeof(uint8_t));
        return f ? h.read<uint8_t>(f) : 0;
    }

    void words(std::initializer_list<uint32_t> values) {
        [output appendBytes:values.begin() length:values.size() * sizeof(uint32_t)];
    }

    bool name(size_t obj, size_t index) {
        NSString *s = airrReadString(h, obj, index);
        const char *text = s.UTF8String;
        if (!text || strlen(text) != [s lengthOfBytesUsingEncoding:NSUTF8StringEncoding]) {
            return false;
        }
        [output appendBytes:text length:strlen(text) + 1];
        return true;
    }

    uint32_t dataType(size_t obj, size_t index) const {
        NSString *text = airrReadString(h, obj, index);
        const char *type = text.UTF8String;
        return type ? static_cast<uint32_t>(parseMslScalarVectorMatrixType(type)) : MTLDataTypeNone;
    }

    static bool buffer(AirrNodeKind kind) {
        return kind == AirrNodeKind::Buffer || kind == AirrNodeKind::ArgumentBuffer;
    }

    bool binding(Node arg, bool nested = false, uint32_t stride = 0) {
        auto [kind, p] = arg;
        if (!h.vtable(p)) {
            return false;
        }
        uint32_t slot = value(p, buffer(kind) ? 2 : 1);
        uint32_t length = nested ? 1 : value(p, buffer(kind) ? 3 : 2, 1);
        if (!length || slot > UINT32_MAX - length) {
            return false;
        }
        auto header = [&](LegacyBinding type, MTLBindingAccess access, size_t unused) {
            uint32_t flags = static_cast<uint32_t>(type) | (static_cast<uint32_t>(access) << kAccessShift);
            if (nested || !byte(p, unused)) {
                flags |= kActive;
            }
            words({flags, slot, length});
        };
        if (kind == AirrNodeKind::Sampler) {
            if (!name(p, 4)) {
                return false;
            }
            header(LegacyBinding::Sampler, MTLBindingAccessReadOnly, 5);
            return true;
        }
        if (kind == AirrNodeKind::Texture) {
            if (!name(p, 6)) {
                return false;
            }
            NSString *type = airrReadString(h, p, 5);
            MTLTextureType texture;
            MTLDataType element;
            const auto spelling = nvair::texture_type(type.UTF8String ?: "");
            const bool depth = spelling.shape.starts_with("depth");
            if (!parseMslTextureType(spelling, texture, element)) {
                return false;
            }
            header(LegacyBinding::Texture, airrAccessToMetal(byte(p, 3)), 7);
            words({static_cast<uint32_t>(element), static_cast<uint32_t>(texture) | (depth ? kDepthTexture : 0)});
            return true;
        }
        if (kind == AirrNodeKind::Constant && nested) {
            if (!name(p, 4)) {
                return false;
            }
            uint32_t type = dataType(p, 3);
            header(LegacyBinding::Constant, MTLBindingAccessReadOnly, 0);
            words({type, MTLPixelFormatInvalid, type, stride, stride});
            return type != MTLDataTypeNone;
        }
        const bool byValue = !nested && kind == AirrNodeKind::Value;
        if ((!buffer(kind) && !byValue) || !name(p, byValue ? 7 : 11)) {
            return false;
        }
        uint32_t size = value(p, byValue ? 4 : 8);
        uint32_t alignment = value(p, byValue ? 5 : 9);
        size_t typeField = h.field(p, byValue ? 3 : 6);
        if ((typeField && h.read<uint32_t>(typeField) >= spans.size()) ||
            (!typeField && kind == AirrNodeKind::ArgumentBuffer)) {
            return false;
        }
        uint32_t element = MTLDataTypeNone;
        if (alignment) {
            if (alignment > UINT16_MAX || (alignment & (alignment - 1))) {
                return false;
            }
            element = typeField ? MTLDataTypeStruct : dataType(p, byValue ? 6 : 10);
        } else if (kind != AirrNodeKind::Buffer ||
                   typeField ||
                   size ||
                   ![airrReadString(h, p, 10) isEqualToString:@"void"]) {
            return false;
        }
        const auto space = byValue ? NVAIR_ADDRESS_SPACE_CONSTANT : byte(p, 5);
        auto type = byValue                                    ? LegacyBinding::Value
                    : space == NVAIR_ADDRESS_SPACE_CONSTANT    ? LegacyBinding::ConstantBuffer
                    : space == NVAIR_ADDRESS_SPACE_THREADGROUP ? LegacyBinding::Threadgroup
                                                               : LegacyBinding::Buffer;
        header(type, byValue ? MTLBindingAccessReadOnly : airrAccessToMetal(byte(p, 4)), byValue ? 8 : 12);
        words({element, MTLPixelFormatInvalid, element, alignment, size});
        return true;
    }

    bool structure(uint32_t index, unsigned depth) {
        Node type = node(index);
        if (type.kind != AirrNodeKind::Struct || !type.payload || depth > kMaxStructDepth) {
            return false;
        }
        // Versioned records use a nonzero type ID. A repeated ID has no member list.
        words({index + 1});
        uint32_t &span = spans[index];
        if (span) {
            return span != UINT32_MAX;
        }
        span = UINT32_MAX;
        size_t field = h.field(type.payload, 0);
        size_t members = h.target(field);
        uint32_t count = members ? h.read<uint32_t>(members) : 0;
        if (!h.vtable(type.payload) || (field && (!members || count > (h.size - members - 4) / sizeof(uint32_t)))) {
            return false;
        }
        words({count});
        uint32_t end = 0;
        for (uint32_t i = 0; i < count; ++i) {
            size_t m = h.target(members + sizeof(uint32_t) * (i + 1));
            if (!m || !name(m, 5)) {
                return false;
            }
            size_t child = h.field(m, 0);
            size_t resource = h.field(m, 7);
            uint32_t argumentIndex = value(m, 8);
            uint32_t stride = value(m, 2);
            uint32_t length = value(m, 3);
            uint32_t element = child ? MTLDataTypeStruct : dataType(m, 4);
            Node ref {};
            if (resource) {
                ref = node(h.read<uint32_t>(resource));
                if (!ref.payload || child) {
                    return false;
                }
                argumentIndex = value(ref.payload, buffer(ref.kind) ? 2 : 1);
                uint32_t arrayLength = value(ref.payload, buffer(ref.kind) ? 3 : 2, 1);
                if (arrayLength > 1) {
                    if (length || !stride || stride % arrayLength) {
                        return false;
                    }
                    stride /= arrayLength;
                    length = arrayLength;
                }
                element = kIndirectArgument;
            }
            if (!stride || !element) {
                return false;
            }
            uint32_t memberType = length ? MTLDataTypeArray : element;
            words({value(m, 1), argumentIndex, memberType, MTLPixelFormatInvalid, memberType});
            NSUInteger strideOffset = output.length;
            if (length) {
                words({length, element, stride, 0, MTLPixelFormatInvalid, element});
            }
            uint32_t step = 1;
            if (ref.payload) {
                words({1});
                if (!binding(ref, true, stride) || !bindingType(ref, depth + 1)) {
                    return false;
                }
            } else if (child) {
                uint32_t childIndex = h.read<uint32_t>(child);
                if (!structure(childIndex, depth + 1)) {
                    return false;
                }
                step = spans[childIndex];
            }
            if (length) {
                [output replaceBytesInRange:NSMakeRange(strideOffset + 3 * sizeof(step), sizeof(step)) withBytes:&step];
            }
            uint64_t next = argumentIndex + static_cast<uint64_t>(step) * (length ? length : 1);
            if (next >= UINT32_MAX) {
                return false;
            }
            end = std::max(end, static_cast<uint32_t>(next));
            words({UINT32_MAX, UINT32_MAX});
        }
        span = std::max(end, 1u);
        return true;
    }

    bool bindingType(Node arg, unsigned depth) {
        if (buffer(arg.kind) || arg.kind == AirrNodeKind::Value) {
            if (size_t field = h.field(arg.payload, arg.kind == AirrNodeKind::Value ? 3 : 6)) {
                return structure(h.read<uint32_t>(field), depth);
            }
        }
        words({0});
        return true;
    }

    dispatch_data_t write(size_t function, MTLFunctionType stage) {
        size_t field = h.field(function, 2);
        size_t args = h.target(field);
        uint32_t count = args ? h.read<uint32_t>(args) : 0;
        if (field && (!args || count > (h.size - args - 4) / sizeof(uint32_t))) {
            return nil;
        }
        [output appendBytes:"MTLPSBIN" length:8];
        words({kVersion});
        if (stage != MTLFunctionTypeFragment) {
            words({0});
        }
        words({0});
        NSUInteger offsets = output.length;
        words({0, 0});
        std::vector<Node> bindings;
        for (uint32_t i = 0; i < count; ++i) {
            Node arg = node(h.read<uint32_t>(args + sizeof(uint32_t) * (1u + i)));
            constexpr uint32_t kInputFamilyMask = ~uint32_t {0xfff};
            auto family = static_cast<AirrNodeKind>(static_cast<uint32_t>(arg.kind) & kInputFamilyMask);
            if (family == AirrNodeKind::KernelInput ||
                family == AirrNodeKind::VertexInput ||
                family == AirrNodeKind::FragmentInput) {
                continue;
            }
            if (!binding(arg)) {
                return nil;
            }
            bindings.push_back(arg);
        }
        // With buffer type information requested, Metal reads one type record per binding in source order.
        for (auto arg : bindings) {
            if (!bindingType(arg, 0)) {
                return nil;
            }
        }
        constexpr uint32_t kEmptySection = 2 * sizeof(uint32_t);
        constexpr uint32_t kFirstStageEnd = sizeof(uint32_t) + kEmptySection;
        if (output.length > UINT32_MAX - kFirstStageEnd - kEmptySection) {
            return nil;
        }
        uint32_t end = static_cast<uint32_t>(output.length);
        uint32_t header[] {end, static_cast<uint32_t>(bindings.size())};
        [output replaceBytesInRange:NSMakeRange(offsets, sizeof(header)) withBytes:header];
        if (stage == MTLFunctionTypeFragment) {
            words({0, 0, 0});
        } else {
            // Input and output attribute lists each carry an absolute end offset and a count.
            const uint32_t firstEnd = end + kFirstStageEnd;
            words({0, firstEnd, 0, firstEnd + kEmptySection, 0, 0, 0});
        }
        return dispatch_data_create(output.bytes, output.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    }
};

static dispatch_data_t legacyReflection(dispatch_data_t data, MTLFunctionType stage, NSString *name) {
    if (!data ||
        (stage != MTLFunctionTypeKernel && stage != MTLFunctionTypeVertex && stage != MTLFunctionTypeFragment)) {
        return nil;
    }
    const void *base = nullptr;
    size_t size = 0;
    dispatch_data_t mapped __attribute__((objc_precise_lifetime)) = dispatch_data_create_map(data, &base, &size);
    auto *bytes = static_cast<const uint8_t *>(base);
    if (!mapped || !unwrapAirrPayload(bytes, size, stage)) {
        return nil;
    }
    NVMTLAirReflectionHeader h {bytes, size};
    size_t root = h.read<uint32_t>(0);
    size_t nodes = h.target(h.field(root, 1));
    size_t stageField = h.functionField(stage);
    size_t functions = h.target(h.field(root, stageField));
    LegacyReflectionWriter writer {h, nodes, std::vector<uint32_t>(h.read<uint32_t>(nodes))};
    uint32_t count = h.read<uint32_t>(functions);
    for (uint32_t i = 0; i < count; ++i) {
        auto fn = writer.node(h.read<uint32_t>(functions + sizeof(uint32_t) * (i + 1)));
        if (static_cast<uint32_t>(fn.kind) == h.functionKind(stage) &&
            [airrReadString(h, fn.payload, 0) isEqualToString:name]) {
            return writer.write(fn.payload, stage);
        }
    }
    return nil;
}

static dispatch_data_t reflectionFromBitcode(id bitcode, MTLFunctionType stage);
static dispatch_data_t stitchingReflectionFromBitcode(id bitcode, NSString *name, NSString **error);

static dispatch_data_t embeddedReflection(id<MTLFunction> function) {
    if ([function isKindOfClass:[NVMTLFunction class]] || ![function respondsToSelector:@selector(reflectionData)]) {
        return nil;
    }
    return validatedReflectionData([static_cast<id<NVMTLFunctionBitcodeSPI>>(function) reflectionData],
                                   function.functionType);
}

static id reflectionBitcode(id<MTLFunction> function) {
    if ([function isKindOfClass:[NVMTLFunction class]] || ![function respondsToSelector:@selector(bitcodeData)]) {
        return nil;
    }
    return [static_cast<id<NVMTLFunctionBitcodeSPI>>(function) bitcodeData];
}

dispatch_data_t functionReflectionData(id<MTLFunction> function, NSUInteger options, NSString **error) {
    constexpr NSUInteger kStitchingReflection = 0x20000000u;
    if (options & kStitchingReflection)
        return stitchingReflectionFromBitcode(reflectionBitcode(function), function.name, error);

    if (dispatch_data_t data = embeddedReflection(function)) {
        return data;
    }
    id bitcode = reflectionBitcode(function);
    if (!bitcode) {
        return nil;
    }
    dispatch_data_t data = reflectionFromBitcode(bitcode, function.functionType);
    // Metal implementations without reflectionData read versioned binding records directly.
    return [function respondsToSelector:@selector(reflectionData)]
               ? data
               : legacyReflection(data, function.functionType, function.name);
}

@interface MTLFunctionReflectionInternal : NSObject
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                         reflectionData:(dispatch_data_t)data
                           functionType:(MTLFunctionType)type
                                options:(MTLPipelineOption)options;
- (NSArray *)arguments;
@end

static NSArray *functionArguments(id<MTLFunction> function, dispatch_data_t data) NS_RETURNS_RETAINED {
    if (!data) {
        data = functionReflectionData(function, 0, nullptr);
    }
    Class cls = objc_lookUpClass("MTLFunctionReflectionInternal");
    if (!data || ![cls instancesRespondToSelector:@selector(initWithDevice:reflectionData:functionType:options:)]) {
        return nil;
    }
    MTLFunctionReflectionInternal *reflection =
        [[cls alloc] initWithDevice:function.device
                     reflectionData:data
                       functionType:function.functionType
                            options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo];
    return reflection ? (reflection.arguments ?: @[]) : nil;
}

MTLComputePipelineReflection *_Nullable NVMTLBuildComputePipelineReflection(NVMTLDevice *device,
                                                                            id<MTLFunction> computeFunction,
                                                                            MTLPipelineOption options,
                                                                            NVMTLComputePipelineState *pso) {
    if (!device || !computeFunction || !(options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo))) {
        return nil;
    }
    const NVAirShaderResult *result = pso.airResult;
    if (!result) {
        return nil;
    }
    dispatch_data_t data = embeddedReflection(computeFunction);
    Class cls = objc_lookUpClass("MTLComputePipelineReflectionInternal");
    if (data && [cls instancesRespondToSelector:@selector(initWithSerializedData:device:options:flags:)]) {
        MTLComputePipelineReflection *reflection = [[cls alloc] initWithSerializedData:data
                                                                                device:device
                                                                               options:options
                                                                                 flags:computeUsageFlags(*result)];
        if (reflection) {
            return reflection;
        }
    }
    if (NSArray *args = functionArguments(computeFunction, data)) {
        return [[NVMTLComputePipelineReflectionImpl alloc] initWithArguments:args
                                                                  usageFlags:computeUsageFlags(*result)];
    }
    return computeReflectionFromAir(device, *result);
}

MTLRenderPipelineReflection *_Nullable NVMTLBuildRenderPipelineReflection(NVMTLDevice *device,
                                                                          MTLRenderPipelineDescriptor *descriptor,
                                                                          MTLPipelineOption options,
                                                                          NVMTLRenderPipelineState *_Nullable pso) {
    if (!device || !descriptor || !(options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo))) {
        return nil;
    }
    dispatch_data_t vertex = embeddedReflection(descriptor.vertexFunction);
    dispatch_data_t fragment = embeddedReflection(descriptor.fragmentFunction);
    Class cls = objc_lookUpClass("MTLRenderPipelineReflectionInternal");
    SEL initSel = @selector(initWithVertexData:fragmentData:serializedVertexDescriptor:device:options:flags:);
    if (vertex && (!descriptor.fragmentFunction || fragment) && [cls instancesRespondToSelector:initSel]) {
        MTLRenderPipelineReflection *reflection = [[cls alloc] initWithVertexData:vertex
                                                                     fragmentData:fragment
                                                       serializedVertexDescriptor:nil
                                                                           device:device
                                                                          options:options
                                                                            flags:pso.reflectionUsageFlags];
        if (reflection) {
            return reflection;
        }
    }
    NSArray *vArgs = functionArguments(descriptor.vertexFunction, vertex);
    NSArray *fArgs =
        descriptor.fragmentFunction ? functionArguments(descriptor.fragmentFunction, fragment) : [[NSArray alloc] init];
    if (vArgs && fArgs) {
        return [[NVMTLRenderPipelineReflectionImpl alloc] initWithVertexArguments:vArgs
                                                                fragmentArguments:fArgs
                                                                  objectArguments:nil
                                                                    meshArguments:nil
                                                                       usageFlags:pso.reflectionUsageFlags];
    }
    return pso.synthesizedReflection;
}

// Resolve LLVM through GPUCompiler so modules and their owner always share one LLVM ABI.
struct NVMTLAirReflectionWriter {
    void *image = dlopen("/System/Library/PrivateFrameworks/GPUCompiler.framework/GPUCompiler", RTLD_LAZY | RTLD_LOCAL);

    template <typename T> T resolve(const char *symbol) const {
        return image ? reinterpret_cast<T>(dlsym(image, symbol)) : nullptr;
    }

    void *(*createContext)() = resolve<decltype(createContext)>("LLVMContextCreate");
    void (*disposeContext)(void *) = resolve<decltype(disposeContext)>("LLVMContextDispose");
    void *(*createBuffer)(const char *,
                          size_t,
                          const char *) = resolve<decltype(createBuffer)>("LLVMCreateMemoryBufferWithMemoryRangeCopy");
    void (*disposeBuffer)(void *) = resolve<decltype(disposeBuffer)>("LLVMDisposeMemoryBuffer");
    int (*parse)(void *, void *, void **, char **) = resolve<decltype(parse)>("LLVMParseBitcodeInContext");
    void (*disposeModule)(void *) = resolve<decltype(disposeModule)>("LLVMDisposeModule");
    int (*verify)(void *) = resolve<decltype(verify)>("MTLVerifyAIRModule");
    void *(*write)(void *) = resolve<decltype(write)>("MTLWriteAIRReflectionToMemoryBuffer");
    const char *(*bufferStart)(void *) = resolve<decltype(bufferStart)>("LLVMGetBufferStart");
    size_t (*bufferSize)(void *) = resolve<decltype(bufferSize)>("LLVMGetBufferSize");

    void *(*findFunction)(void *, const char *) = resolve<decltype(findFunction)>("LLVMGetNamedFunction");
    void *(*copyMetadata)(void *, size_t *) = resolve<decltype(copyMetadata)>("LLVMGlobalCopyAllMetadata");
    void (*disposeMetadata)(void *) = resolve<decltype(disposeMetadata)>("LLVMDisposeValueMetadataEntries");
    unsigned (*kindID)(void *, const char *, unsigned) = resolve<decltype(kindID)>("LLVMGetMDKindIDInContext");
    unsigned (*kind)(void *, unsigned) = resolve<decltype(kind)>("LLVMValueMetadataEntriesGetKind");
    void *(*metadata)(void *, unsigned) = resolve<decltype(metadata)>("LLVMValueMetadataEntriesGetMetadata");
    void *(*asValue)(void *, void *) = resolve<decltype(asValue)>("LLVMMetadataAsValue");
    unsigned (*operandCount)(void *) = resolve<decltype(operandCount)>("LLVMGetMDNodeNumOperands");
    void (*operands)(void *, void **) = resolve<decltype(operands)>("LLVMGetMDNodeOperands");
    void *(*isString)(void *) = resolve<decltype(isString)>("LLVMIsAMDString");
    const char *(*string)(void *, unsigned *) = resolve<decltype(string)>("LLVMGetMDString");

    unsigned (*namedCount)(void *, const char *) = resolve<decltype(namedCount)>("LLVMGetNamedMetadataNumOperands");
    void (*namedOperands)(void *,
                          const char *,
                          void **) = resolve<decltype(namedOperands)>("LLVMGetNamedMetadataOperands");
    void *(*isNode)(void *) = resolve<decltype(isNode)>("LLVMIsAMDNode");
    void *(*isInt)(void *) = resolve<decltype(isInt)>("LLVMIsAConstantInt");
    void *(*typeOf)(void *) = resolve<decltype(typeOf)>("LLVMTypeOf");
    unsigned (*intWidth)(void *) = resolve<decltype(intWidth)>("LLVMGetIntTypeWidth");
    uint64_t (*intValue)(void *) = resolve<decltype(intValue)>("LLVMConstIntGetZExtValue");
    bool hasMetadataNodes = findFunction && operandCount && operands && isString && string;
    bool hasStitching =
        hasMetadataNodes && namedCount && namedOperands && isNode && isInt && typeOf && intWidth && intValue;

    // Older LLVM exports GlobalObject::getMetadata(unsigned) but no C API for global attachments.
    bool hasEntries = copyMetadata && disposeMetadata && kind && metadata;
    void *(*globalMetadata)(const void *, unsigned) =
        hasEntries ? nullptr : resolve<decltype(globalMetadata)>("_ZNK4llvm12GlobalObject11getMetadataEj");
    bool hasMetadata = hasMetadataNodes && (hasEntries || globalMetadata) && kindID && asValue;
    bool ready = createContext &&
                 disposeContext &&
                 createBuffer &&
                 disposeBuffer &&
                 parse &&
                 disposeModule &&
                 verify &&
                 write &&
                 bufferStart &&
                 bufferSize;
};

static const NVMTLAirReflectionWriter &airReflectionWriter() {
    static const NVMTLAirReflectionWriter writer {};
    return writer;
}

template <typename F> static void withAirModule(id bitcode, F consume) {
    NSData *data = extractNSDataFromBitcodeObj(bitcode);
    if (!data ||
        data.length < 4 ||
        (memcmp(data.bytes, "BC\xc0\xde", 4) && memcmp(data.bytes, "\xde\xc0\x17\x0b", 4))) {
        return;
    }
    const auto &writer = airReflectionWriter();
    if (!writer.ready) {
        return;
    }
    static std::mutex sAirReflLock;
    std::lock_guard<std::mutex> lock(sAirReflLock);
    using AirHandle = std::unique_ptr<void, void (*)(void *)>;
    AirHandle context(writer.createContext(), writer.disposeContext);
    AirHandle input(writer.createBuffer(static_cast<const char *>(data.bytes), data.length, "AIR"),
                    writer.disposeBuffer);
    void *module = nullptr;
    if (!context || !input || writer.parse(context.get(), input.get(), &module, nullptr) != 0 || !module) {
        return;
    }
    AirHandle parsed(module, writer.disposeModule);
    if (!writer.verify(parsed.get())) {
        return;
    }
    consume(writer, context.get(), parsed.get());
}

static dispatch_data_t reflectionFromBitcode(id bitcode, MTLFunctionType stage) {
    dispatch_data_t result = nil;
    withAirModule(bitcode, [&](const NVMTLAirReflectionWriter &writer, void *, void *module) {
        std::unique_ptr<void, void (*)(void *)> output(writer.write(module), writer.disposeBuffer);
        if (!output) {
            return;
        }
        const char *bytes = writer.bufferStart(output.get());
        size_t size = writer.bufferSize(output.get());
        if (bytes && size) {
            result = validatedReflectionData(
                dispatch_data_create(bytes, size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT), stage);
        }
    });
    return result;
}

// Stitching describes logical arguments. One struct can span several physical AIR inputs.
struct NVMTLStitchingWriter {
    const NVMTLAirReflectionWriter &api;
    NSMutableData *data = [[NSMutableData alloc] init];

    std::vector<void *> children(void *value) const {
        const unsigned count = value && api.isNode(value) ? api.operandCount(value) : 0;
        // Metal materializes member arrays on the reader's stack.
        constexpr unsigned kMaxOperands = 1024;
        if (count > kMaxOperands)
            return {};
        std::vector<void *> items(count);
        if (count)
            api.operands(value, items.data());
        return items;
    }

    std::string_view string(void *value) const {
        unsigned length = 0;
        const char *bytes = value && api.isString(value) ? api.string(value, &length) : nullptr;
        return bytes ? std::string_view(bytes, length) : std::string_view();
    }

    uint32_t number(void *value) const {
        if (!value || !api.isInt(value) || api.intWidth(api.typeOf(value)) != 32)
            return UINT32_MAX;
        return static_cast<uint32_t>(api.intValue(value));
    }

    void word(uint32_t value) { [data appendBytes:&value length:sizeof(value)]; }

    bool label(void *value) {
        if (value) {
            const auto name = string(value);
            if (!name.data() || name.find('\0') != std::string_view::npos)
                return false;
            [data appendBytes:name.data() length:name.size()];
        }
        [data appendBytes:"" length:1];
        return true;
    }

    static MTLDataType integral(std::string_view tag) {
        if (tag == "air.int_type")
            return MTLDataTypeInt;
        if (tag == "air.uint_type")
            return MTLDataTypeUInt;
        if (tag == "air.long_type")
            return MTLDataTypeLong;
        if (tag == "air.ulong_type")
            return MTLDataTypeULong;
        if (tag == "air.short_type")
            return MTLDataTypeShort;
        if (tag == "air.ushort_type")
            return MTLDataTypeUShort;
        if (tag == "air.char_type")
            return MTLDataTypeChar;
        if (tag == "air.uchar_type")
            return MTLDataTypeUChar;
        if (tag == "air.bool_type")
            return MTLDataTypeBool;
        return MTLDataTypeNone;
    }

    static MTLDataType scalar(std::string_view tag) {
        if (tag == "air.float_type")
            return MTLDataTypeFloat;
        if (tag == "air.half_type")
            return MTLDataTypeHalf;
        if (@available(macOS 14.0, *)) {
            if (tag == "air.bfloat_type")
                return MTLDataTypeBFloat;
        }
        return integral(tag);
    }

    MTLDataType valueType(const std::vector<void *> &type) const {
        if (type.size() < 4)
            return MTLDataTypeNone;
        const auto tag = string(type[0]);
        if (tag != "air.vector_type" && tag != "air.packed_vector_type" && tag != "air.matrix_type")
            return scalar(tag);
        if (type.size() < 6)
            return MTLDataTypeNone;
        const auto base = children(type[4]);
        const auto element = base.empty() ? MTLDataTypeNone : scalar(string(base[0]));
        const uint32_t columns = number(type[5]);
        if (!element || columns < 2 || columns > 4)
            return MTLDataTypeNone;
        if (tag != "air.matrix_type")
            return static_cast<MTLDataType>(element + columns - 1);
        if (type.size() < 7 || (element != MTLDataTypeFloat && element != MTLDataTypeHalf))
            return MTLDataTypeNone;
        const uint32_t rows = number(type[6]);
        if (rows < 2 || rows > 4)
            return MTLDataTypeNone;
        const auto first = element == MTLDataTypeFloat ? MTLDataTypeFloat2x2 : MTLDataTypeHalf2x2;
        return static_cast<MTLDataType>(first + (columns - 2) * 3 + rows - 2);
    }

    struct TypeRecord {
        uint32_t kind;
        uint32_t size;
        uint32_t alignment;
        uint32_t element;
        uint32_t textureType;
        uint32_t arrayElement;
        uint32_t access;
        uint32_t arrayLength;
    };

    static constexpr unsigned kMaxTypeDepth = 16;

    bool describe(const std::vector<void *> &type, TypeRecord &record, unsigned depth) const {
        if (depth >= kMaxTypeDepth || type.size() < 4)
            return false;
        record.size = number(type[1]);
        record.alignment = number(type[2]);
        if (!record.size ||
            record.size == UINT32_MAX ||
            !record.alignment ||
            (record.alignment & (record.alignment - 1)) ||
            record.size % record.alignment)
            return false;
        const auto tag = string(type[0]);
        if (tag == "air.enum_type") {
            if (type.size() != 6)
                return false;
            const auto base = children(type[5]);
            // Enums have storage in AIR but an empty stitching type.
            return base.size() == 4 &&
                   integral(string(base[0])) != MTLDataTypeNone &&
                   number(base[1]) == record.size &&
                   number(base[2]) == record.alignment;
        }
        if (tag == "air.sampler_type") {
            record.kind = MTLDataTypeSampler;
            return true;
        }
        if ((tag.starts_with("air.texture_") || tag.starts_with("air.depth_")) && type.size() >= 6) {
            constexpr uint32_t kDepth = 1u << 16;
            static constexpr struct {
                std::string_view tag;
                uint32_t dimension;
            } textures[] {
                {"air.texture_1d_type", MTLTextureType1D},
                {"air.texture_1d_array_type", MTLTextureType1DArray},
                {"air.texture_2d_type", MTLTextureType2D},
                {"air.texture_2d_array_type", MTLTextureType2DArray},
                {"air.texture_2d_ms_type", MTLTextureType2DMultisample},
                {"air.texture_2d_ms_array_type", MTLTextureType2DMultisampleArray},
                {"air.texture_3d_type", MTLTextureType3D},
                {"air.texture_cube_type", MTLTextureTypeCube},
                {"air.texture_cube_array_type", MTLTextureTypeCubeArray},
                {"air.texture_buffer_1d_type", MTLTextureTypeTextureBuffer},
                {"air.depth_2d_type", kDepth | MTLTextureType2D},
                {"air.depth_2d_array_type", kDepth | MTLTextureType2DArray},
                {"air.depth_2d_ms_type", kDepth | MTLTextureType2DMultisample},
                {"air.depth_2d_ms_array_type", kDepth | MTLTextureType2DMultisampleArray},
                {"air.depth_cube_type", kDepth | MTLTextureTypeCube},
                {"air.depth_cube_array_type", kDepth | MTLTextureTypeCubeArray},
            };
            const auto *match = std::find_if(
                std::begin(textures), std::end(textures), [tag](const auto &entry) { return tag == entry.tag; });
            if (match == std::end(textures))
                return false;
            record.kind = MTLDataTypeTexture;
            record.textureType = match->dimension;
            const auto access = string(type[5]);
            if (access == "write")
                record.access = MTLBindingAccessWriteOnly;
            else if (access == "read_write")
                record.access = MTLBindingAccessReadWrite;
            else if (access != "read" && access != "sample")
                return false;
            record.element = static_cast<uint32_t>(valueType(children(type[4])));
            return record.element != 0;
        }
        if (tag == "air.array_type" || tag == "air.array_of_type") {
            if (type.size() != 6)
                return false;
            TypeRecord element {};
            const auto item = children(type[4]);
            record.arrayLength = number(type[5]);
            if (!record.arrayLength ||
                !describe(item, element, depth + 1) ||
                element.alignment != record.alignment ||
                uint64_t(element.size) * record.arrayLength != record.size)
                return false;
            // C arrays carry the immediate type category, independent of vector width or matrix dimensions.
            constexpr uint32_t kMatrixElement = 136;
            constexpr uint32_t kVectorElement = 137;
            const auto elementTag = string(item[0]);
            record.kind = tag == "air.array_type" ? MTLDataTypeArray : MTLDataTypeNone;
            if (elementTag == "air.vector_type" || elementTag == "air.packed_vector_type")
                record.element = kVectorElement;
            else if (elementTag == "air.matrix_type")
                record.element = kMatrixElement;
            else
                record.element = element.kind;
            return true;
        }
        record.kind = static_cast<uint32_t>(tag == "air.struct_type" ? MTLDataTypeStruct : valueType(type));
        return record.kind != 0;
    }

    bool writeType(void *node, unsigned depth = 0, uint32_t available = UINT32_MAX) {
        auto type = children(node);
        if (type.size() < 4 || number(type[1]) > available)
            return false;
        const auto tag = string(type[0]);
        const bool reference = tag == "air.lvalue_reference_type" || tag == "air.pointer_type";
        if (reference) {
            if (type.size() != 5)
                return false;
            type = children(type[4]);
        }
        TypeRecord record {};
        if (!describe(type, record, depth))
            return false;
        if (record.kind == MTLDataTypeNone)
            record = TypeRecord {};
        // Resource handles contribute to AIR array extents but have no inline data in Metal.
        if (record.kind == MTLDataTypeTexture || record.kind == MTLDataTypeSampler) {
            record.size = 0;
            record.alignment = 0;
        }
        const bool structure = record.kind == MTLDataTypeStruct;
        if (reference) {
            // References encode the pointee's AIR address space in the access word.
            record.access = 0;
            record.textureType = 0;
            for (auto *qualifier : children(type[3])) {
                const auto attr = children(qualifier);
                if (attr.size() == 2 && string(attr[0]) == "air.address_space") {
                    record.access = number(attr[1]);
                    if (record.access > NVAIR_ADDRESS_SPACE_THREADGROUP)
                        return false;
                }
            }
            record.arrayElement = record.element;
            record.arrayLength = 0;
            record.element = record.kind;
            record.kind = MTLDataTypePointer;
        }
        [data appendBytes:&record length:sizeof(record)];
        if (!structure)
            return true;
        if (type.size() < 6)
            return false;
        const auto members = children(type[5]);
        // Metal omits the type name for nested struct members.
        if (members.empty() || !label(depth ? nullptr : type[4]))
            return false;
        word(static_cast<uint32_t>(members.size()));
        for (void *field : members) {
            const auto m = children(field);
            if (m.size() < 5 || string(m[0]) != "air.record_field" || !label(m[4]))
                return false;
            const uint32_t offset = number(m[1]);
            if (offset >= record.size)
                return false;
            word(offset);
            word(UINT32_MAX);
            if (!writeType(m[3], depth + 1, record.size - offset))
                return false;
        }
        return true;
    }

    dispatch_data_t signature(void *info) {
        const auto sig = children(info);
        if (sig.size() < 2 || string(sig[0]) != "air.stitching_info")
            return nil;
        constexpr uint32_t kArgumentTag = 0x14;
        constexpr uint32_t kVoidType = 61;
        word(0);
        word(0);
        word(static_cast<uint32_t>(sig.size() - 1));
        // AIR puts the return type first. Metal consumes it as the last, unnamed record.
        for (size_t i = 0; i < sig.size() - 1; ++i) {
            const bool output = i == sig.size() - 2;
            void *infoNode = sig[1];
            void *name = nullptr;
            if (!output) {
                const auto arg = children(sig[i + 2]);
                if (arg.size() < 2 || string(arg[0]) != "air.stitching_argument")
                    return nil;
                infoNode = arg[1];
                if (arg.size() > 2)
                    name = arg[2];
            }
            if (!label(name))
                return nil;
            word(kArgumentTag);
            word(0);
            word(0);
            if (output && !infoNode) {
                TypeRecord result {};
                result.kind = kVoidType;
                [data appendBytes:&result length:sizeof(result)];
            } else {
                const auto arg = children(infoNode);
                if (arg.size() < 2 || string(arg[0]) != "air.stitching_type" || !writeType(arg[1]))
                    return nil;
            }
            if (data.length > UINT32_MAX)
                return nil;
        }
        const uint32_t end = static_cast<uint32_t>(data.length);
        [data replaceBytesInRange:NSMakeRange(sizeof(end), sizeof(end)) withBytes:&end];
        word(0);
        return dispatch_data_create(data.bytes, data.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    }
};

static dispatch_data_t stitchingReflectionFromBitcode(id bitcode, NSString *name, NSString **error) {
    dispatch_data_t result = nil;
    NSString *failure = bitcode ? @"Unable to read stitching AIR" : nil;
    withAirModule(bitcode, [&](const NVMTLAirReflectionWriter &api, void *, void *module) {
        if (!api.hasStitching) {
            failure = @"Stitching metadata API unavailable";
            return;
        }
        failure = nil;
        void *fn = name.UTF8String ? api.findFunction(module, name.UTF8String) : nullptr;
        const unsigned count = api.namedCount(module, "air.visible");
        if (!fn || !count)
            return;
        std::vector<void *> entries(count);
        api.namedOperands(module, "air.visible", entries.data());
        NVMTLStitchingWriter writer {api};
        for (void *entry : entries) {
            const auto fields = writer.children(entry);
            if (fields.size() >= 4 && fields[0] == fn && fields[3]) {
                result = writer.signature(fields[3]);
                if (!result)
                    failure = @"Cannot serialize stitching signature";
                return;
            }
        }
    });
    if (result)
        return result;
    if (error)
        *error = failure;
    // Metal reads the stream even on error. An empty signature has no records and a trailing zero.
    static constexpr uint32_t kEmpty[] {0, 3 * sizeof(uint32_t), 0, 0};
    return dispatch_data_create(kEmpty, sizeof(kEmpty), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
}

static NSData *openCLMetadata(id<MTLFunction> function, const NVAirReflection &refl, NSUInteger count) {
    NSMutableDictionary *info = [[NSMutableDictionary alloc] init];
    if (refl.has_fixed_workgroup_size) {
        const auto &size = refl.workgroup_size;
        info[@"air.work_group_size"] = @[ @(size[0]), @(size[1]), @(size[2]) ];
    }
    NSString *name = [function.name copy];
    NSData *source = count && name ? [extractNSDataFromBitcodeObj(reflectionBitcode(function)) copy] : nil;
    static NSCache<NSArray *, NSData *> *cache;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        cache = [[NSCache alloc] init];
        cache.countLimit = 64;
        cache.totalCostLimit = 4u << 20;
    });
    NSArray *key = source && source.length <= cache.totalCostLimit
                       ? @[ source, name, @(count), info[@"air.work_group_size"] ?: @[] ]
                       : nil;
    NSData *cached = key ? [cache objectForKey:key] : nil;
    if (cached) {
        return cached.length ? cached : nil;
    }
    bool found = false;
    withAirModule(source, [&](const NVMTLAirReflectionWriter &api, void *ctx, void *module) {
        if (!api.hasMetadata || !name.UTF8String) {
            return;
        }
        void *fn = api.findFunction(module, name.UTF8String);
        if (!fn) {
            return;
        }
        size_t n = 0;
        std::unique_ptr<void, void (*)(void *)> entries(api.hasEntries ? api.copyMetadata(fn, &n) : nullptr,
                                                        api.disposeMetadata);
        found = n <= UINT_MAX && (entries || !n);
        if (!found) {
            return;
        }
        // Only complete source-order arrays may be passed to the OpenCL argument reader.
        for (NSString *key in @[ @"kernel_arg_name", @"kernel_arg_type", @"kernel_arg_type_qual" ]) {
            const unsigned kind = api.kindID(ctx, key.UTF8String, static_cast<unsigned>(key.length));
            void *attachment = api.globalMetadata ? api.globalMetadata(fn, kind) : nullptr;
            for (unsigned i = 0; i < n; ++i) {
                if (api.kind(entries.get(), i) == kind) {
                    attachment = api.metadata(entries.get(), i);
                    break;
                }
            }
            void *node = attachment ? api.asValue(ctx, attachment) : nullptr;
            if (!node || api.operandCount(node) != count) {
                continue;
            }
            std::vector<void *> values(count);
            api.operands(node, values.data());
            NSMutableArray *items = [[NSMutableArray alloc] initWithCapacity:count];
            for (auto value : values) {
                if (!value || !api.isString(value)) {
                    break;
                }
                unsigned size = 0;
                const char *bytes = api.string(value, &size);
                if (!bytes && size > 0u) {
                    break;
                }
                NSString *item =
                    size ? [[NSString alloc] initWithBytes:bytes length:size encoding:NSUTF8StringEncoding] : @"";
                if (!item) {
                    break;
                }
                if ([key isEqualToString:@"kernel_arg_type_qual"]) {
                    NSArray *words = [item componentsSeparatedByString:@" "];
                    unsigned flags = ([words containsObject:@"const"] ? 1u : 0u) |
                                     ([words containsObject:@"restrict"] ? 2u : 0u) |
                                     ([words containsObject:@"volatile"] ? 4u : 0u);
                    [items addObject:@(flags << 17)];
                } else {
                    [items addObject:item];
                }
            }
            if (items.count == count) {
                info[[@"air." stringByAppendingString:key]] = items;
            }
        }
    });
    NSData *result = info.count ? [NSPropertyListSerialization dataWithPropertyList:info
                                                                             format:NSPropertyListBinaryFormat_v1_0
                                                                            options:0
                                                                              error:nil]
                                : nil;
    // A verified kernel without argument info is a valid cache hit.
    if (key && found && (result || !info.count)) {
        [cache setObject:result ?: [[NSData alloc] init] forKey:key cost:source.length + result.length];
    }
    return result;
}
