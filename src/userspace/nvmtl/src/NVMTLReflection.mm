//
// NVMTLReflection.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "NVMTLReflection.hpp"
#import <objc/message.h>

#include <dlfcn.h>
#include <mutex>
#include <string_view>

NSData *extractNSDataFromBitcodeObj(id obj) {
    if (!obj) {
        return nil;
    }
    if ([obj isKindOfClass:[NSData class]]) {
        return static_cast<NSData *>(obj);
    }
    // dispatch_data_t returned by private Metal SPI can be copied safely via dispatch_data_apply.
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

@interface NVMTLReflectionStructMember : MTLStructMember
- (instancetype)initWithName:(NSString *)name
                      offset:(NSUInteger)offset
                    dataType:(MTLDataType)dataType
                  structType:(nullable MTLStructType *)structType
                   arrayType:(nullable MTLArrayType *)arrayType;
@end

@implementation NVMTLReflectionStructMember {
    NSString *_name;
    NSUInteger _offset;
    MTLDataType _dataType;
    MTLStructType *_structType;
    MTLArrayType *_arrayType;
}

- (instancetype)initWithName:(NSString *)name
                      offset:(NSUInteger)offset
                    dataType:(MTLDataType)dataType
                  structType:(nullable MTLStructType *)structType
                   arrayType:(nullable MTLArrayType *)arrayType {
    self = [super init];
    if (!self) {
        return nil;
    }
    _name = name ? [name copy] : @"";
    _offset = offset;
    _dataType = dataType;
    _structType = structType;
    _arrayType = arrayType;
    return self;
}

- (NSString *)name {
    return _name;
}
- (NSUInteger)offset {
    return _offset;
}
- (MTLDataType)dataType {
    return _dataType;
}
- (nullable MTLStructType *)structType {
    return _structType;
}
- (nullable MTLArrayType *)arrayType {
    return _arrayType;
}
- (nullable MTLPointerType *)pointerType {
    return nil;
}
- (nullable MTLTextureReferenceType *)textureReferenceType {
    return nil;
}
- (NSUInteger)argumentIndex {
    return NSNotFound;
}
@end

@interface NVMTLReflectionArrayType : MTLArrayType
- (instancetype)initWithArrayLength:(NSUInteger)length
                        elementType:(MTLDataType)elementType
                             stride:(NSUInteger)stride
                  elementStructType:(nullable MTLStructType *)structType
                   elementArrayType:(nullable MTLArrayType *)arrayType;
@end

@implementation NVMTLReflectionArrayType {
    NSUInteger _length;
    MTLDataType _elementType;
    NSUInteger _stride;
    MTLStructType *_elementStructType;
    MTLArrayType *_elementArrayType;
}

- (instancetype)initWithArrayLength:(NSUInteger)length
                        elementType:(MTLDataType)elementType
                             stride:(NSUInteger)stride
                  elementStructType:(nullable MTLStructType *)structType
                   elementArrayType:(nullable MTLArrayType *)arrayType {
    self = [super init];
    if (!self) {
        return nil;
    }
    _length = length;
    _elementType = elementType;
    _stride = stride;
    _elementStructType = structType;
    _elementArrayType = arrayType;
    return self;
}

- (MTLDataType)dataType {
    return MTLDataTypeArray;
}
- (MTLDataType)elementType {
    return _elementType;
}
- (NSUInteger)arrayLength {
    return _length;
}
- (NSUInteger)stride {
    return _stride;
}
- (NSUInteger)argumentIndexStride {
    return 0u;
}
- (nullable MTLStructType *)elementStructType {
    return _elementStructType;
}
- (nullable MTLArrayType *)elementArrayType {
    return _elementArrayType;
}
- (nullable MTLPointerType *)elementPointerType {
    return nil;
}
- (nullable MTLTextureReferenceType *)elementTextureReferenceType {
    return nil;
}
@end

@interface NVMTLReflectionStructType : MTLStructType
- (instancetype)initWithMembers:(nullable NSArray<MTLStructMember *> *)members;
@end

@implementation NVMTLReflectionStructType {
    NSArray<MTLStructMember *> *_members;
}

- (instancetype)init {
    return [self initWithMembers:@[]];
}

- (instancetype)initWithMembers:(nullable NSArray<MTLStructMember *> *)members {
    self = [super init];
    if (!self) {
        return nil;
    }
    _members = members ? [members copy] : @[];
    return self;
}

- (MTLDataType)dataType {
    return MTLDataTypeStruct;
}
- (NSArray<MTLStructMember *> *)members {
    return _members;
}
- (nullable MTLStructMember *)memberByName:(NSString *)name {
    for (MTLStructMember *m in _members) {
        if ([m.name isEqualToString:name]) {
            return m;
        }
    }
    return nil;
}
@end

@interface NVMTLReflectionPointerType : MTLPointerType
- (instancetype)initWithElementType:(MTLDataType)elementType
                             access:(MTLBindingAccess)access
                          alignment:(NSUInteger)alignment
                           dataSize:(NSUInteger)dataSize
                   isConstantBuffer:(BOOL)isConstantBuffer
                         elemStruct:(nullable MTLStructType *)elemStruct
                          elemArray:(nullable MTLArrayType *)elemArray;
@end

@implementation NVMTLReflectionPointerType {
    MTLDataType _elementType;
    MTLBindingAccess _access;
    NSUInteger _alignment;
    NSUInteger _dataSize;
    BOOL _isConstantBuffer;
    MTLStructType *_elemStruct;
    MTLArrayType *_elemArray;
}

- (instancetype)initWithElementType:(MTLDataType)elementType
                             access:(MTLBindingAccess)access
                          alignment:(NSUInteger)alignment
                           dataSize:(NSUInteger)dataSize
                   isConstantBuffer:(BOOL)isConstantBuffer
                         elemStruct:(nullable MTLStructType *)elemStruct
                          elemArray:(nullable MTLArrayType *)elemArray {
    self = [super init];
    if (!self) {
        return nil;
    }
    _elementType = elementType;
    _access = access;
    _alignment = alignment;
    _dataSize = dataSize;
    _isConstantBuffer = isConstantBuffer;
    _elemStruct = elemStruct;
    _elemArray = elemArray;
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
    return NO;
}
- (BOOL)isConstantBuffer {
    return _isConstantBuffer;
}
- (nullable MTLStructType *)elementStructType {
    return _elemStruct;
}
- (nullable MTLArrayType *)elementArrayType {
    return _elemArray;
}
- (nullable MTLType *)elementTypeDescription {
    if (_elemStruct) {
        return _elemStruct;
    }
    return _elemArray;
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

static constexpr uint32_t kDefaultBufferAlignment = 16u;

@interface NVMTLReflectionArgument
    : MTLArgument <MTLBinding, MTLBufferBinding, MTLTextureBinding, MTLThreadgroupBinding, MTLObjectPayloadBinding>
- (instancetype)initWithAirBinding:(const NVAirBinding *)binding;
- (instancetype)initInactiveBuffer:(NSUInteger)index;
- (instancetype)initWithName:(NSString *)name
                        type:(MTLBindingType)type
                      access:(MTLBindingAccess)access
                       index:(NSUInteger)index
                 arrayLength:(NSUInteger)arrayLength
              bufferDataType:(MTLDataType)bufferDataType
              bufferDataSize:(NSUInteger)bufferDataSize
                   alignment:(NSUInteger)alignment
            isConstantBuffer:(BOOL)isConstantBuffer
                 pointerType:(nullable NVMTLReflectionPointerType *)pointerType
                 textureType:(MTLTextureType)textureType
             textureDataType:(MTLDataType)textureDataType
              isDepthTexture:(BOOL)isDepthTexture
              textureRefType:(nullable NVMTLReflectionTextureReferenceType *)textureRefType
          threadgroupMemSize:(NSUInteger)threadgroupMemSize;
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
    NSUInteger _threadgroupMemSize;
    BOOL _inactive;
    MTLTextureType _textureType;
    BOOL _isDepthTexture;
    BOOL _isConstantBuffer;
    MTLDataType _textureDataType;
    NVMTLReflectionPointerType *_pointerType;
    NVMTLReflectionTextureReferenceType *_textureRefType;
}

- (instancetype)initWithName:(NSString *)name
                        type:(MTLBindingType)type
                      access:(MTLBindingAccess)access
                       index:(NSUInteger)index
                 arrayLength:(NSUInteger)arrayLength
              bufferDataType:(MTLDataType)bufferDataType
              bufferDataSize:(NSUInteger)bufferDataSize
                   alignment:(NSUInteger)alignment
            isConstantBuffer:(BOOL)isConstantBuffer
                 pointerType:(nullable NVMTLReflectionPointerType *)pointerType
                 textureType:(MTLTextureType)textureType
             textureDataType:(MTLDataType)textureDataType
              isDepthTexture:(BOOL)isDepthTexture
              textureRefType:(nullable NVMTLReflectionTextureReferenceType *)textureRefType
          threadgroupMemSize:(NSUInteger)threadgroupMemSize {
    self = [super init];
    if (!self) {
        return nil;
    }
    _name = name ? [name copy] : @"";
    _type = type;
    _access = access;
    _index = index;
    _arrayLength = arrayLength;
    _bufferDataType = bufferDataType;
    _bufferDataSize = bufferDataSize;
    _alignment = alignment;
    _isConstantBuffer = isConstantBuffer;
    _pointerType = pointerType;
    _textureType = textureType;
    _textureDataType = textureDataType;
    _isDepthTexture = isDepthTexture;
    _textureRefType = textureRefType;
    _threadgroupMemSize = threadgroupMemSize;
    return self;
}

- (instancetype)initWithAirBinding:(const NVAirBinding *)binding {
    self = [super init];
    if (!self) {
        return nil;
    }
    _name = (binding && binding->name[0] != '\0') ? [NSString stringWithUTF8String:binding->name] : @"";
    const bool payload = binding && binding->kind == NVAIR_BINDING_OBJECT_PAYLOAD;
    const bool texture = binding && binding->kind == NVAIR_BINDING_TEXTURE;
    _alignment = payload                         ? binding->payload_alignment
                 : binding && binding->alignment ? binding->alignment
                                                 : kDefaultBufferAlignment;
    _textureType = texture && binding->texture_dimension == 3   ? MTLTextureType3D
                   : texture && binding->texture_dimension == 1 ? MTLTextureType1D
                                                                : MTLTextureType2D;
    _index = binding ? static_cast<NSUInteger>(binding->slot) : 0u;
    _arrayLength = (binding && binding->array_size > 1u) ? static_cast<NSUInteger>(binding->array_size) : 0u;
    _bufferDataType = MTLDataTypeStruct;
    _bufferDataSize = binding ? static_cast<NSUInteger>(binding->elem_size) : 0u;
    _isDepthTexture = (binding && binding->is_depth_texture) ? YES : NO;
    _isConstantBuffer =
        (binding && binding->kind == NVAIR_BINDING_BUFFER && binding->address_space == NVAIR_ADDRESS_SPACE_CONSTANT)
            ? YES
            : NO;
    if (binding && binding->tex_data_type == 1u) {
        _textureDataType = MTLDataTypeInt;
    } else if (binding && binding->tex_data_type == 2u) {
        _textureDataType = MTLDataTypeUInt;
    } else {
        _textureDataType = MTLDataTypeFloat;
    }
    if (!binding) {
        _type = MTLBindingTypeBuffer;
        _access = MTLBindingAccessReadOnly;
        _pointerType = [[NVMTLReflectionPointerType alloc] initWithElementType:MTLDataTypeStruct
                                                                        access:_access
                                                                     alignment:_alignment
                                                                      dataSize:_bufferDataSize
                                                              isConstantBuffer:_isConstantBuffer
                                                                    elemStruct:[[NVMTLReflectionStructType alloc] init]
                                                                     elemArray:nil];
        return self;
    }
    switch (binding->kind) {
    case NVAIR_BINDING_TEXTURE:
        _type = MTLBindingTypeTexture;
        break;
    case NVAIR_BINDING_SAMPLER:
        _type = MTLBindingTypeSampler;
        break;
    case NVAIR_BINDING_VISIBLE_FUNCTION_TABLE:
        _type = MTLBindingTypeVisibleFunctionTable;
        break;
    case NVAIR_BINDING_OBJECT_PAYLOAD:
        _type = MTLBindingTypeObjectPayload;
        break;
    case NVAIR_BINDING_THREADGROUP:
        _type = MTLBindingTypeThreadgroupMemory;
        break;
    case NVAIR_BINDING_BUFFER:
    case NVAIR_BINDING_INDIRECT_BUFFER:
    default:
        _type = MTLBindingTypeBuffer;
        break;
    }
    switch (binding->access) {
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
        _pointerType = [[NVMTLReflectionPointerType alloc] initWithElementType:MTLDataTypeStruct
                                                                        access:_access
                                                                     alignment:_alignment
                                                                      dataSize:_bufferDataSize
                                                              isConstantBuffer:_isConstantBuffer
                                                                    elemStruct:[[NVMTLReflectionStructType alloc] init]
                                                                     elemArray:nil];
    } else if (_type == MTLBindingTypeTexture) {
        _textureRefType = [[NVMTLReflectionTextureReferenceType alloc] initWithAccess:_access
                                                                      textureDataType:_textureDataType
                                                                          textureType:_textureType
                                                                       isDepthTexture:_isDepthTexture];
    }
    return self;
}

- (instancetype)initInactiveBuffer:(NSUInteger)index {
    self = [self initWithAirBinding:nullptr];
    if (self) {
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
    return _threadgroupMemSize;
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
- (NSArray<id<MTLBinding>> *)objectBindings {
    return static_cast<NSArray<id<MTLBinding>> *>(_objectArguments);
}
- (NSArray<id<MTLBinding>> *)meshBindings {
    return static_cast<NSArray<id<MTLBinding>> *>(_meshArguments);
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

NSArray<MTLArgument *> *buildArgumentsFromAirReflection(const NVAirReflection *refl) NS_RETURNS_RETAINED {
    if (!refl || refl->num_bindings == 0u) {
        return @[];
    }
    const uint32_t n = (refl->num_bindings <= NVAIR_MAX_BINDINGS) ? refl->num_bindings : NVAIR_MAX_BINDINGS;
    NSMutableArray<NVMTLReflectionArgument *> *args = [[NSMutableArray alloc] initWithCapacity:n];
    for (uint32_t i = 0u; i < n; ++i) {
        NVMTLReflectionArgument *arg = [[NVMTLReflectionArgument alloc] initWithAirBinding:&refl->bindings[i]];
        if (arg) {
            [args addObject:arg];
        }
    }
    return args;
}

static uint64_t computeUsageFlags(const NVAirShaderResult &result) {
    return (result.slm_size ? kNVMTLComputeUsageKernelRegSpill : 0ull) |
           (result.num_control_barriers ? kNVMTLComputeUsageTgBarrier : 0ull);
}

MTLComputePipelineReflection *computeReflectionFromAir(const NVAirShaderResult &result) NS_RETURNS_RETAINED {
    return [[NVMTLComputePipelineReflectionImpl alloc]
        initWithArguments:buildArgumentsFromAirReflection(&result.reflection)
               usageFlags:computeUsageFlags(result)];
}

static NSData *openCLMetadata(id<MTLFunction> function,
                              const NVAirReflection &refl,
                              NSUInteger count) NS_RETURNS_RETAINED;

MTLComputePipelineReflection *openCLReflection(id<MTLFunction> function,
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
        NVMTLReflectionArgument *arg = [[NVMTLReflectionArgument alloc] initWithAirBinding:&binding];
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

    size_t field(size_t object, size_t index) const {
        if (object < 8 || object > size - 4) {
            return 0;
        }
        // FlatBuffers can share a vtable on either side of the object.
        const size_t table = object - read<int32_t>(object);
        const size_t extent = read<uint16_t>(table);
        if (table < 8 || table > size || extent < 6 + 2 * index || extent > size - table || extent % 2) {
            return 0;
        }
        const size_t length = read<uint16_t>(table + 2);
        if (length > size - object) {
            return 0;
        }
        for (size_t i = 4; i < extent; i += 2) {
            const size_t entry = read<uint16_t>(table + i);
            if (entry && (entry < 4 || entry >= length)) {
                return 0;
            }
        }
        const size_t offset = read<uint16_t>(table + 4 + 2 * index);
        return offset && offset + 4 <= length ? object + offset : 0;
    }

    size_t target(size_t offset) const {
        const size_t delta = read<uint32_t>(offset);
        return offset && delta >= 4 && offset + delta <= size - 4 ? offset + delta : 0;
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
        const size_t stageField = stage == MTLFunctionTypeVertex ? 5 : stage == MTLFunctionTypeFragment ? 2 : 4;
        const size_t functions = target(field(root, stageField));
        const size_t numFunctions = read<uint32_t>(functions);
        const size_t index = read<uint32_t>(functions + 4);
        if (!functions || !numFunctions || numFunctions > (size - functions - 4) / 4 || index >= count) {
            return false;
        }
        const size_t node = target(nodes + 4 + index * 4);
        const uint32_t kind = stage == MTLFunctionTypeVertex ? 3 : stage == MTLFunctionTypeFragment ? 1 : 2;
        const size_t type = field(node, 0);
        if (!type || read<uint32_t>(type) != kind) {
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

static MTLDataType parseMslScalarVectorMatrixType(const char *s, size_t len) {
    if (!s || len == 0u) {
        return MTLDataTypeNone;
    }
    std::string_view sv(s, len);
    while (!sv.empty() && sv.front() == ' ') {
        sv.remove_prefix(1u);
    }
    if (sv.rfind("packed_", 0u) == 0u) {
        sv.remove_prefix(7u);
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

static void parseMslTextureTypeString(
    const char *s, size_t len, MTLTextureType &outTexType, MTLDataType &outDataType, BOOL &outDepth) {
    outTexType = MTLTextureType2D;
    outDataType = MTLDataTypeFloat;
    outDepth = NO;
    if (!s || len == 0u) {
        return;
    }
    std::string_view sv(s, len);
    const size_t lt = sv.find('<');
    std::string_view base = (lt == std::string_view::npos) ? sv : sv.substr(0u, lt);
    if (base.rfind("depth", 0u) == 0u) {
        outDepth = YES;
    }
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
    }
    if (lt != std::string_view::npos) {
        const size_t comma = sv.find(',', lt + 1u);
        const size_t gt = sv.find('>', lt + 1u);
        const size_t end = (comma != std::string_view::npos && comma < gt) ? comma : gt;
        if (end != std::string_view::npos && end > lt + 1u) {
            std::string_view elem = sv.substr(lt + 1u, end - (lt + 1u));
            while (!elem.empty() && elem.front() == ' ') {
                elem.remove_prefix(1u);
            }
            if (elem == "half") {
                outDataType = MTLDataTypeHalf;
            } else if (elem == "int") {
                outDataType = MTLDataTypeInt;
            } else if (elem == "uint") {
                outDataType = MTLDataTypeUInt;
            } else if (elem == "short") {
                outDataType = MTLDataTypeShort;
            } else if (elem == "ushort") {
                outDataType = MTLDataTypeUShort;
            } else {
                outDataType = MTLDataTypeFloat;
            }
        }
    }
}

static MTLBindingAccess airrAccessToMetal(uint8_t acc) {
    if (acc == 2u) {
        return MTLBindingAccessWriteOnly;
    }
    if (acc == 3u) {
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
        return @"";
    }
    const uint32_t len = h.read<uint32_t>(strObj);
    if (len == 0u || len >= h.size - strObj - 4u || h.bytes[strObj + 4u + len] != 0u) {
        return @"";
    }
    return [[NSString alloc] initWithBytes:h.bytes + strObj + 4u length:len encoding:NSUTF8StringEncoding] ?: @"";
}

enum class AirrNodeKind : uint32_t {
    Buffer = 0x40000u,
    Sampler = 0x40001u,
    Texture = 0x40002u,
    Struct = 0x80001u,
};

static NVMTLReflectionStructType *decodeAirrStruct(const NVMTLAirReflectionHeader &h,
                                                   size_t nodesVec,
                                                   uint32_t nodeCount,
                                                   uint32_t nodeIdx,
                                                   unsigned depth) NS_RETURNS_RETAINED {
    constexpr unsigned kMaxStructDepth = 16u;
    if (depth > kMaxStructDepth || nodeIdx >= nodeCount) {
        return [[NVMTLReflectionStructType alloc] init];
    }
    const size_t node = h.target(nodesVec + 4u + static_cast<size_t>(nodeIdx) * 4u);
    const size_t kindField = h.field(node, 0u);
    if (!node || !kindField || h.read<AirrNodeKind>(kindField) != AirrNodeKind::Struct) {
        return [[NVMTLReflectionStructType alloc] init];
    }
    const size_t payload = h.target(h.field(node, 1u));
    const size_t membersVec = payload ? h.target(h.field(payload, 0u)) : 0u;
    if (!membersVec) {
        return [[NVMTLReflectionStructType alloc] init];
    }
    const uint32_t numMembers = h.read<uint32_t>(membersVec);
    if (numMembers > (h.size - membersVec - 4u) / 4u) {
        return [[NVMTLReflectionStructType alloc] init];
    }
    NSMutableArray<MTLStructMember *> *members = [[NSMutableArray alloc] initWithCapacity:numMembers];
    for (uint32_t i = 0u; i < numMembers; ++i) {
        const size_t mObj = h.target(membersVec + 4u + static_cast<size_t>(i) * 4u);
        if (!mObj) {
            continue;
        }
        const size_t childField = h.field(mObj, 0u);
        const size_t offField = h.field(mObj, 1u);
        const size_t strideField = h.field(mObj, 2u);
        const size_t arrLenField = h.field(mObj, 3u);
        const uint32_t offset = offField ? h.read<uint32_t>(offField) : 0u;
        const uint32_t stride = strideField ? h.read<uint32_t>(strideField) : 0u;
        const uint32_t arrLen = arrLenField ? h.read<uint32_t>(arrLenField) : 0u;
        NSString *typeStr = airrReadString(h, mObj, 4u);
        NSString *name = airrReadString(h, mObj, 5u);

        MTLDataType elemType = MTLDataTypeNone;
        MTLStructType *elemStruct = nil;
        if (childField) {
            elemType = MTLDataTypeStruct;
            elemStruct = decodeAirrStruct(h, nodesVec, nodeCount, h.read<uint32_t>(childField), depth + 1u);
        } else {
            const char *utf8 = typeStr.UTF8String;
            elemType = parseMslScalarVectorMatrixType(utf8, utf8 ? strlen(utf8) : 0u);
        }

        MTLDataType memberType = elemType;
        MTLStructType *memberStruct = nil;
        MTLArrayType *memberArray = nil;
        if (arrLen > 0u) {
            memberType = MTLDataTypeArray;
            memberArray = [[NVMTLReflectionArrayType alloc] initWithArrayLength:arrLen
                                                                    elementType:elemType
                                                                         stride:stride
                                                              elementStructType:elemStruct
                                                               elementArrayType:nil];
        } else {
            memberStruct = elemStruct;
        }
        NVMTLReflectionStructMember *member = [[NVMTLReflectionStructMember alloc] initWithName:name
                                                                                         offset:offset
                                                                                       dataType:memberType
                                                                                     structType:memberStruct
                                                                                      arrayType:memberArray];
        if (member) {
            [members addObject:member];
        }
    }
    return [[NVMTLReflectionStructType alloc] initWithMembers:members];
}

// Decodes validated AIRR FlatBuffers into typed Metal reflection arguments when Metal only parses MTLPSBIN.
static NSArray<NVMTLReflectionArgument *> *_Nullable decodeAirrArguments(
    dispatch_data_t data, MTLFunctionType stage, NSString *_Nullable fnName) NS_RETURNS_RETAINED {
    if (!data) {
        return nil;
    }
    const void *base = nullptr;
    size_t size = 0u;
    dispatch_data_t mapped = dispatch_data_create_map(data, &base, &size);
    if (!mapped || !base || size < sizeof(uint64_t)) {
        return nil;
    }
    const auto *bytes = static_cast<const uint8_t *>(base);
    if (!unwrapAirrPayload(bytes, size, stage)) {
        return nil;
    }
    NVMTLAirReflectionHeader h {bytes, size};
    const size_t root = h.read<uint32_t>(0u);
    const size_t nodesVec = h.target(h.field(root, 1u));
    const uint32_t nodeCount = h.read<uint32_t>(nodesVec);
    const size_t stageField = stage == MTLFunctionTypeVertex ? 5u : stage == MTLFunctionTypeFragment ? 2u : 4u;
    const size_t funcsVec = h.target(h.field(root, stageField));
    const uint32_t numFuncs = h.read<uint32_t>(funcsVec);
    if (!funcsVec || numFuncs == 0u || numFuncs > (size - funcsVec - 4u) / 4u) {
        return nil;
    }

    size_t chosenFunc = 0u;
    for (uint32_t fi = 0u; fi < numFuncs; ++fi) {
        const uint32_t fIdx = h.read<uint32_t>(funcsVec + 4u + static_cast<size_t>(fi) * 4u);
        if (fIdx >= nodeCount) {
            continue;
        }
        const size_t fNode = h.target(nodesVec + 4u + static_cast<size_t>(fIdx) * 4u);
        const size_t fPayload = fNode ? h.target(h.field(fNode, 1u)) : 0u;
        if (!fPayload) {
            continue;
        }
        if (!chosenFunc) {
            chosenFunc = fPayload;
        }
        if (fnName && [airrReadString(h, fPayload, 0u) isEqualToString:fnName]) {
            chosenFunc = fPayload;
            break;
        }
    }
    if (!chosenFunc) {
        return nil;
    }

    const size_t argsField = h.field(chosenFunc, 2u);
    if (!argsField) {
        return [[NSArray alloc] init];
    }
    const size_t argsVec = h.target(argsField);
    const uint32_t numArgs = argsVec ? h.read<uint32_t>(argsVec) : 0u;
    if (!argsVec || numArgs > (size - argsVec - 4u) / 4u) {
        return nil;
    }

    NSMutableArray<NVMTLReflectionArgument *> *out = [[NSMutableArray alloc] initWithCapacity:numArgs];
    for (uint32_t ai = 0u; ai < numArgs; ++ai) {
        const uint32_t aIdx = h.read<uint32_t>(argsVec + 4u + static_cast<size_t>(ai) * 4u);
        if (aIdx >= nodeCount) {
            continue;
        }
        const size_t aNode = h.target(nodesVec + 4u + static_cast<size_t>(aIdx) * 4u);
        const size_t kindField = aNode ? h.field(aNode, 0u) : 0u;
        const size_t payload = aNode ? h.target(h.field(aNode, 1u)) : 0u;
        if (!kindField || !payload) {
            continue;
        }
        const auto kind = h.read<AirrNodeKind>(kindField);
        if (kind == AirrNodeKind::Buffer) {
            const size_t idxField = h.field(payload, 2u);
            const size_t arrField = h.field(payload, 3u);
            const size_t accField = h.field(payload, 4u);
            const size_t asField = h.field(payload, 5u);
            const size_t typeNodeField = h.field(payload, 6u);
            const size_t sizeField = h.field(payload, 8u);
            const size_t alignField = h.field(payload, 9u);

            const uint32_t slot = idxField ? h.read<uint32_t>(idxField) : 0u;
            const uint32_t rawArrLen = arrField ? h.read<uint32_t>(arrField) : 1u;
            const NSUInteger arrLen = rawArrLen > 1u ? rawArrLen : 0u;
            const MTLBindingAccess access =
                accField ? airrAccessToMetal(h.read<uint8_t>(accField)) : MTLBindingAccessReadOnly;
            const uint8_t addrSpace = asField ? h.read<uint8_t>(asField) : NVAIR_ADDRESS_SPACE_DEVICE;
            const uint32_t dataSize = sizeField ? h.read<uint32_t>(sizeField) : 0u;
            const uint32_t align =
                (alignField && h.read<uint32_t>(alignField)) ? h.read<uint32_t>(alignField) : kDefaultBufferAlignment;
            NSString *typeStr = airrReadString(h, payload, 10u);
            NSString *name = airrReadString(h, payload, 11u);

            if (addrSpace == NVAIR_ADDRESS_SPACE_THREADGROUP) {
                NVMTLReflectionArgument *arg =
                    [[NVMTLReflectionArgument alloc] initWithName:name
                                                             type:MTLBindingTypeThreadgroupMemory
                                                           access:access
                                                            index:slot
                                                      arrayLength:arrLen
                                                   bufferDataType:MTLDataTypeNone
                                                   bufferDataSize:0u
                                                        alignment:align
                                                 isConstantBuffer:NO
                                                      pointerType:nil
                                                      textureType:MTLTextureType2D
                                                  textureDataType:MTLDataTypeFloat
                                                   isDepthTexture:NO
                                                   textureRefType:nil
                                               threadgroupMemSize:dataSize];
                if (arg) {
                    [out addObject:arg];
                }
                continue;
            }

            MTLDataType bufType = MTLDataTypeNone;
            MTLStructType *elemStruct = nil;
            if (typeNodeField) {
                bufType = MTLDataTypeStruct;
                elemStruct = decodeAirrStruct(h, nodesVec, nodeCount, h.read<uint32_t>(typeNodeField), 0u);
            } else {
                const char *utf8 = typeStr.UTF8String;
                bufType = parseMslScalarVectorMatrixType(utf8, utf8 ? strlen(utf8) : 0u);
            }
            const BOOL isConst = (addrSpace == NVAIR_ADDRESS_SPACE_CONSTANT) ? YES : NO;
            NVMTLReflectionPointerType *ptrType = [[NVMTLReflectionPointerType alloc] initWithElementType:bufType
                                                                                                   access:access
                                                                                                alignment:align
                                                                                                 dataSize:dataSize
                                                                                         isConstantBuffer:isConst
                                                                                               elemStruct:elemStruct
                                                                                                elemArray:nil];
            NVMTLReflectionArgument *arg = [[NVMTLReflectionArgument alloc] initWithName:name
                                                                                    type:MTLBindingTypeBuffer
                                                                                  access:access
                                                                                   index:slot
                                                                             arrayLength:arrLen
                                                                          bufferDataType:bufType
                                                                          bufferDataSize:dataSize
                                                                               alignment:align
                                                                        isConstantBuffer:isConst
                                                                             pointerType:ptrType
                                                                             textureType:MTLTextureType2D
                                                                         textureDataType:MTLDataTypeFloat
                                                                          isDepthTexture:NO
                                                                          textureRefType:nil
                                                                      threadgroupMemSize:0u];
            if (arg) {
                [out addObject:arg];
            }
        } else if (kind == AirrNodeKind::Sampler) {
            const size_t idxField = h.field(payload, 1u);
            const size_t arrField = h.field(payload, 2u);
            const uint32_t slot = idxField ? h.read<uint32_t>(idxField) : 0u;
            const uint32_t rawArrLen = arrField ? h.read<uint32_t>(arrField) : 1u;
            NSString *name = airrReadString(h, payload, 4u);
            NVMTLReflectionArgument *arg = [[NVMTLReflectionArgument alloc] initWithName:name
                                                                                    type:MTLBindingTypeSampler
                                                                                  access:MTLBindingAccessReadOnly
                                                                                   index:slot
                                                                             arrayLength:rawArrLen > 1u ? rawArrLen : 0u
                                                                          bufferDataType:MTLDataTypeNone
                                                                          bufferDataSize:0u
                                                                               alignment:0u
                                                                        isConstantBuffer:NO
                                                                             pointerType:nil
                                                                             textureType:MTLTextureType2D
                                                                         textureDataType:MTLDataTypeFloat
                                                                          isDepthTexture:NO
                                                                          textureRefType:nil
                                                                      threadgroupMemSize:0u];
            if (arg) {
                [out addObject:arg];
            }
        } else if (kind == AirrNodeKind::Texture) {
            const size_t idxField = h.field(payload, 1u);
            const size_t arrField = h.field(payload, 2u);
            const size_t accField = h.field(payload, 3u);
            const uint32_t slot = idxField ? h.read<uint32_t>(idxField) : 0u;
            const uint32_t rawArrLen = arrField ? h.read<uint32_t>(arrField) : 1u;
            const MTLBindingAccess access =
                accField ? airrAccessToMetal(h.read<uint8_t>(accField)) : MTLBindingAccessReadOnly;
            NSString *typeStr = airrReadString(h, payload, 5u);
            NSString *name = airrReadString(h, payload, 6u);
            MTLTextureType texType = MTLTextureType2D;
            MTLDataType texDataType = MTLDataTypeFloat;
            BOOL isDepth = NO;
            const char *utf8 = typeStr.UTF8String;
            parseMslTextureTypeString(utf8, utf8 ? strlen(utf8) : 0u, texType, texDataType, isDepth);
            NVMTLReflectionTextureReferenceType *texRef =
                [[NVMTLReflectionTextureReferenceType alloc] initWithAccess:access
                                                            textureDataType:texDataType
                                                                textureType:texType
                                                             isDepthTexture:isDepth];
            NVMTLReflectionArgument *arg = [[NVMTLReflectionArgument alloc] initWithName:name
                                                                                    type:MTLBindingTypeTexture
                                                                                  access:access
                                                                                   index:slot
                                                                             arrayLength:rawArrLen > 1u ? rawArrLen : 0u
                                                                          bufferDataType:MTLDataTypeNone
                                                                          bufferDataSize:0u
                                                                               alignment:0u
                                                                        isConstantBuffer:NO
                                                                             pointerType:nil
                                                                             textureType:texType
                                                                         textureDataType:texDataType
                                                                          isDepthTexture:isDepth
                                                                          textureRefType:texRef
                                                                      threadgroupMemSize:0u];
            if (arg) {
                [out addObject:arg];
            }
        }
    }
    return out;
}

static NSArray<NVMTLReflectionArgument *> *_Nullable airrArgumentsForFunction(
    id<MTLFunction> _Nullable function, dispatch_data_t _Nullable existingData) NS_RETURNS_RETAINED {
    if (!function) {
        return nil;
    }
    if (existingData) {
        if (NSArray<NVMTLReflectionArgument *> *decoded =
                decodeAirrArguments(existingData, function.functionType, function.name)) {
            return decoded;
        }
    }
    if ([function isKindOfClass:[NVMTLFunction class]] || ![function respondsToSelector:@selector(bitcodeData)]) {
        return nil;
    }
    dispatch_data_t data =
        reflectionFromBitcode([static_cast<id<NVMTLFunctionBitcodeSPI>>(function) bitcodeData], function.functionType);
    return decodeAirrArguments(data, function.functionType, function.name);
}

dispatch_data_t embeddedReflection(id<MTLFunction> function) {
    if (![function respondsToSelector:@selector(reflectionData)]) {
        return nil;
    }
    return validatedReflectionData([static_cast<id<NVMTLFunctionBitcodeSPI>>(function) reflectionData],
                                   function.functionType);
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
    if (NSArray<NVMTLReflectionArgument *> *airrArgs = airrArgumentsForFunction(computeFunction, data)) {
        return [[NVMTLComputePipelineReflectionImpl alloc] initWithArguments:airrArgs
                                                                  usageFlags:computeUsageFlags(*result)];
    }
    return computeReflectionFromAir(*result);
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
    NSArray<NVMTLReflectionArgument *> *vArgs = airrArgumentsForFunction(descriptor.vertexFunction, vertex);
    NSArray<NVMTLReflectionArgument *> *fArgs = descriptor.fragmentFunction
                                                    ? airrArgumentsForFunction(descriptor.fragmentFunction, fragment)
                                                    : [[NSArray alloc] init];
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

    bool hasMetadata = findFunction &&
                       copyMetadata &&
                       disposeMetadata &&
                       kindID &&
                       kind &&
                       metadata &&
                       asValue &&
                       operandCount &&
                       operands &&
                       isString &&
                       string;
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
    using Handle = std::unique_ptr<void, void (*)(void *)>;
    Handle context(writer.createContext(), writer.disposeContext);
    Handle input(writer.createBuffer(static_cast<const char *>(data.bytes), data.length, "AIR"), writer.disposeBuffer);
    void *module = nullptr;
    if (!context || !input || writer.parse(context.get(), input.get(), &module, nullptr) != 0 || !module) {
        return;
    }
    Handle parsed(module, writer.disposeModule);
    if (!writer.verify(parsed.get())) {
        return;
    }
    consume(writer, context.get(), parsed.get());
}

dispatch_data_t reflectionFromBitcode(id bitcode, MTLFunctionType stage) {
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

// macOS 26 x86_64 stitching reflection uses a packed argument stream, not AIRR.
// Only handle visible functions carrying an explicit stitching signature.
dispatch_data_t stitchingReflectionFromBitcode(id bitcode, NSString *name) {
    dispatch_data_t result = nil;
    withAirModule(bitcode, [&](const NVMTLAirReflectionWriter &api, void *, void *module) {
        auto count = api.resolve<unsigned (*)(void *, const char *)>("LLVMGetNamedMetadataNumOperands");
        auto get = api.resolve<void (*)(void *, const char *, void **)>("LLVMGetNamedMetadataOperands");
        auto node = api.resolve<void *(*)(void *)>("LLVMIsAMDNode");
        if (!api.hasMetadata || !count || !get || !node || !name.UTF8String) return;
        auto fn = api.findFunction(module, name.UTF8String);
        unsigned n = count(module, "air.visible");
        if (!fn || !n || n > 65536) return;
        std::vector<void *> entries(n);
        get(module, "air.visible", entries.data());
        auto children = [&](void *v) {
            unsigned k = v && node(v) ? api.operandCount(v) : 0;
            std::vector<void *> out(k <= 1024 ? k : 0);
            if (!out.empty()) api.operands(v, out.data());
            return out;
        };
        auto str = [&](void *v) {
            unsigned len = 0;
            const char *s = v && api.isString(v) ? api.string(v, &len) : nullptr;
            return s && len <= 4096 ? std::string(s, len) : std::string();
        };
        for (auto entry : entries) {
            auto f = children(entry);
            if (f.size() < 4 || f[0] != fn) continue;
            auto sig = children(f[3]);
            if (sig.size()<2 || str(sig[0])!="air.stitching_info") return;
            auto isInt = api.resolve<void *(*)(void *)>("LLVMIsAConstantInt");
            auto value = api.resolve<uint64_t (*)(void *)>("LLVMConstIntGetZExtValue");
            if (!isInt || !value) return;
            auto number = [&](void *v) -> uint32_t {
                return v && isInt(v) && value(v)<0xffffffffu ? uint32_t(value(v)) : UINT32_MAX;
            };
            NSMutableData *buf = [NSMutableData data];
            auto word = [&](uint32_t x) { [buf appendBytes:&x length:4]; };
            auto text = [&](const std::string &s) {
                [buf appendBytes:s.c_str() length:s.size()+1];
            };
            // Use logical stitching types. A Core Image sampler spans multiple AIR inputs.
            auto type = [&](auto &self, void *v, unsigned depth) -> bool {
                auto t = children(v);
                if (depth>2 || t.size()<4 || buf.length>1048576) return false;
                auto tag = str(t[0]);
                uint32_t size=number(t[1]), align=number(t[2]);
                if (!size || !align || size>65536 || align>256) return false;
                uint32_t dt=0, element=0, texture=0;
                auto scalar = [&](const std::string &s) -> uint32_t {
                    if (s=="air.float_type") return MTLDataTypeFloat;
                    if (s=="air.half_type") return MTLDataTypeHalf;
                    if (s=="air.int_type") return MTLDataTypeInt;
                    if (s=="air.uint_type") return MTLDataTypeUInt;
                    if (s=="air.short_type") return MTLDataTypeShort;
                    if (s=="air.ushort_type") return MTLDataTypeUShort;
                    if (s=="air.bool_type") return MTLDataTypeBool;
                    return 0;
                };
                if (tag=="air.vector_type" || tag=="air.matrix_type") {
                    if (t.size()<6) return false;
                    auto base=children(t[4]);
                    if (base.empty() || !(dt=scalar(str(base[0])))) return false;
                    unsigned cols=number(t[5]);
                    if (cols<2 || cols>4) return false;
                    if (tag=="air.vector_type") dt+=cols-1;
                    else {
                        if (t.size()<7 || (dt!=MTLDataTypeFloat && dt!=MTLDataTypeHalf)) return false;
                        unsigned rows=number(t[6]);
                        if (rows<2 || rows>4 || rows!=cols) return false;
                        dt+=4+(cols-2)*3+rows-2;
                    }
                } else if (tag=="air.texture_2d_type") {
                    if (t.size()<6 || str(t[5])!="sample") return false;
                    auto base=children(t[4]);
                    if (base.empty() || !(element=scalar(str(base[0])))) return false;
                    dt=MTLDataTypeTexture;
                    texture=MTLTextureType2D;
                } else if (tag=="air.sampler_type") dt=MTLDataTypeSampler;
                else if (tag=="air.struct_type") {
                    if (depth || t.size()<6) return false;
                    auto name=str(t[4]);
                    if (name!="coreimage::Sampler" && name!="coreimage::Destination") return false;
                    dt=MTLDataTypeStruct;
                } else if (tag=="air.lvalue_reference_type" && t.size()==5) {
                    auto m=children(t[4]);
                    if (m.size()!=7 || str(m[0])!="air.matrix_type" ||
                        number(m[5])!=4 || number(m[6])!=4) return false;
                    auto base=children(m[4]);
                    if (base.empty() || str(base[0])!="air.float_type") return false;
                    dt=MTLDataTypePointer;
                    element=MTLDataTypeFloat4x4;
                    size=number(m[1]); align=number(m[2]);
                    if (size!=64 || align!=16) return false;
                } else if (!(dt=scalar(tag))) return false;
                word(dt); word(size); word(align); word(element);
                word(texture); word(0); word(0); word(1);
                if (dt==MTLDataTypeStruct) {
                    auto fields=children(t[5]);
                    if (str(t[4])=="coreimage::Destination") {
                        // CIColorKernel adds _dst even when the kernel ignores coordinates.
                        if (fields.size()!=1 || size!=8 || align!=8) return false;
                        auto field=children(fields[0]);
                        if (field.size()<5 || number(field[1])!=0 || number(field[2])!=8 ||
                            str(field[4])!="c") return false;
                        auto vec=children(field[3]);
                        if (vec.size()!=6 || str(vec[0])!="air.vector_type" ||
                            number(vec[5])!=2) return false;
                        auto base=children(vec[4]);
                        if (base.empty() || str(base[0])!="air.float_type") return false;
                    } else if (fields.size()!=4) return false;
                    text(str(t[4])); word(uint32_t(fields.size()));
                    for (auto field:fields) {
                        auto m=children(field);
                        if (m.size()<5 || str(m[0])!="air.record_field" ||
                            number(m[1])>=size || str(m[4]).find('\0')!=std::string::npos) return false;
                        text(str(m[4])); word(number(m[1])); word(0);
                        if (!self(self,m[3],depth+1)) return false;
                    }
                }
                return true;
            };
            // Version zero. Count includes a final record for the return value.
            word(0); word(0); word(uint32_t(sig.size()-1));
            for (size_t i=0;i<sig.size()-1;++i) {
                bool output=i==sig.size()-2;
                auto arg=children(output ? sig[1] : sig[i+2]);
                if (!output && (arg.size()<3 || str(arg[0])!="air.stitching_argument")) return;
                auto info=output ? arg : children(arg[1]);
                if (info.size()<2 || str(info[0])!="air.stitching_type") return;
                auto label=output ? std::string() : str(arg[2]);
                if (label.find('\0')!=std::string::npos) return;
                text(label); word(0x214); word(uint32_t(i)); word(0);
                if (!type(type,info[1],0)) return;
            }
            uint32_t end = uint32_t(buf.length);
            [buf replaceBytesInRange:NSMakeRange(4,4) withBytes:&end];
            word(0);
            result = dispatch_data_create(buf.bytes, buf.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            return;
        }
    });
    if (!result) {
        // Metal ignores the status and dereferences the data, so describe unsupported types as an empty signature.
        static constexpr uint32_t kEmpty[] = {0u, 12u, 0u, 0u};
        result = dispatch_data_create(kEmpty, sizeof(kEmpty), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    }
    return result;
}

static NSData *openCLMetadata(id<MTLFunction> function, const NVAirReflection &refl, NSUInteger count) {
    NSMutableDictionary *info = [[NSMutableDictionary alloc] init];
    if (refl.has_fixed_workgroup_size) {
        const auto &size = refl.workgroup_size;
        info[@"air.work_group_size"] = @[ @(size[0]), @(size[1]), @(size[2]) ];
    }
    id bitcode = [function respondsToSelector:@selector(bitcodeData)]
                     ? [static_cast<id<NVMTLFunctionBitcodeSPI>>(function) bitcodeData]
                     : nil;
    NSString *name = [function.name copy];
    NSData *source = count && name && [bitcode isKindOfClass:[NSData class]] ? [bitcode copy] : nil;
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
        std::unique_ptr<void, void (*)(void *)> entries(api.copyMetadata(fn, &n), api.disposeMetadata);
        found = n <= UINT_MAX && (entries || !n);
        if (!found || !entries) {
            return;
        }
        // Only complete source-order arrays may be passed to the OpenCL argument reader.
        for (NSString *key in @[ @"kernel_arg_name", @"kernel_arg_type", @"kernel_arg_type_qual" ]) {
            const unsigned kind = api.kindID(ctx, key.UTF8String, static_cast<unsigned>(key.length));
            for (unsigned i = 0; i < n; ++i) {
                if (api.kind(entries.get(), i) != kind) {
                    continue;
                }
                void *node = api.asValue(ctx, api.metadata(entries.get(), i));
                if (!node || api.operandCount(node) != count) {
                    break;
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
                break;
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
