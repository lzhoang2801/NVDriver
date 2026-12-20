//
// NVMTLPipeline.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"
#import <objc/message.h>

#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <string_view>
#include <unordered_set>

static MTLFunctionType toMtlFunctionType(NVAirStage stage) {
    switch (stage) {
    case NVAIR_STAGE_VERTEX:
        return MTLFunctionTypeVertex;
    case NVAIR_STAGE_FRAGMENT:
        return MTLFunctionTypeFragment;
    case NVAIR_STAGE_COMPUTE:
        return MTLFunctionTypeKernel;
    case NVAIR_STAGE_OBJECT:
        return static_cast<MTLFunctionType>(6);
    case NVAIR_STAGE_MESH:
        return static_cast<MTLFunctionType>(7);
    default:
        return MTLFunctionTypeKernel;
    }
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

@protocol NVMTLFunctionBitcodeSPI <NSObject>
@optional
- (nullable id)bitcodeData;
- (nullable id)precompiledOutput;
- (nullable id)reflectionData;
- (nullable id)functionConstantValues;
@end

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
        return 4u;
    }
}

static std::vector<NVAirFunctionConstant> extractFunctionConstants(MTLFunctionConstantValues *constantValues,
                                                                   id<MTLFunction> _Nullable fn) {
    std::vector<NVAirFunctionConstant> out;
    if (!constantValues) {
        return out;
    }
    id<NVMTLFunctionConstantValuesSPI> fcv =
        static_cast<id<NVMTLFunctionConstantValuesSPI>>(static_cast<id>(constantValues));

    if ([constantValues respondsToSelector:@selector(newIndexedConstantArray)]) {
        NSArray *indexed = [fcv newIndexedConstantArray];
        for (id item in indexed) {
            id<NVMTLConstantValueEntrySPI> entry = static_cast<id<NVMTLConstantValueEntrySPI>>(item);
            if (![item respondsToSelector:@selector(index)] ||
                ![item respondsToSelector:@selector(dataType)] ||
                ![item respondsToSelector:@selector(data)]) {
                continue;
            }
            const void *ptr = [entry data];
            if (!ptr) {
                continue;
            }
            uint32_t sz = functionConstantByteSize([entry dataType]);
            if (sz > sizeof(NVAirFunctionConstant::data)) {
                sz = sizeof(NVAirFunctionConstant::data);
            }
            NVAirFunctionConstant fc {};
            fc.index = static_cast<uint32_t>([entry index]);
            fc.byte_size = sz;
            memcpy(fc.data, ptr, sz);
            out.push_back(fc);
        }
    }

    if (fn &&
        [constantValues respondsToSelector:@selector(newNamedConstantArray)] &&
        [fn respondsToSelector:@selector(functionConstantsDictionary)]) {
        NSDictionary<NSString *, MTLFunctionConstant *> *dict = [fn functionConstantsDictionary];
        NSArray *named = [fcv newNamedConstantArray];
        for (id item in named) {
            id<NVMTLConstantValueEntrySPI> entry = static_cast<id<NVMTLConstantValueEntrySPI>>(item);
            if (![item respondsToSelector:@selector(name)] ||
                ![item respondsToSelector:@selector(dataType)] ||
                ![item respondsToSelector:@selector(data)]) {
                continue;
            }
            NSString *cname = [entry name];
            const void *ptr = [entry data];
            MTLFunctionConstant *meta = cname ? dict[cname] : nil;
            if (!meta || !ptr) {
                continue;
            }
            uint32_t sz = functionConstantByteSize([entry dataType]);
            if (sz > sizeof(NVAirFunctionConstant::data)) {
                sz = sizeof(NVAirFunctionConstant::data);
            }
            NVAirFunctionConstant fc {};
            fc.index = static_cast<uint32_t>(meta.index);
            fc.byte_size = sz;
            memcpy(fc.data, ptr, sz);
            out.push_back(fc);
        }
    }

    return out;
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wdeprecated-implementations"

// Matches MTLRenderPipelineReflectionInternal::_flags bit layout.
static constexpr uint64_t kNVMTLRenderUsageFragWritesDepth = (1ull << 2);
static constexpr uint64_t kNVMTLRenderUsageVertRegSpill = (1ull << 3);
static constexpr uint64_t kNVMTLRenderUsageFragRegSpill = (1ull << 4);
static constexpr uint64_t kNVMTLRenderUsageVertWritesPointSize = (1ull << 7);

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
                             access:(MTLArgumentAccess)access
                          alignment:(NSUInteger)alignment
                           dataSize:(NSUInteger)dataSize
                   isConstantBuffer:(BOOL)isConstantBuffer
                         elemStruct:(nullable MTLStructType *)elemStruct
                          elemArray:(nullable MTLArrayType *)elemArray;
@end

@implementation NVMTLReflectionPointerType {
    MTLDataType _elementType;
    MTLArgumentAccess _access;
    NSUInteger _alignment;
    NSUInteger _dataSize;
    BOOL _isConstantBuffer;
    MTLStructType *_elemStruct;
    MTLArrayType *_elemArray;
}

- (instancetype)initWithElementType:(MTLDataType)elementType
                             access:(MTLArgumentAccess)access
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
- (MTLArgumentAccess)access {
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
- (instancetype)initWithAccess:(MTLArgumentAccess)access
               textureDataType:(MTLDataType)textureDataType
                   textureType:(MTLTextureType)textureType
                isDepthTexture:(BOOL)isDepthTexture;
@end

@implementation NVMTLReflectionTextureReferenceType {
    MTLArgumentAccess _access;
    MTLDataType _textureDataType;
    MTLTextureType _textureType;
    BOOL _isDepthTexture;
}

- (instancetype)initWithAccess:(MTLArgumentAccess)access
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
- (MTLArgumentAccess)access {
    return _access;
}
- (BOOL)isDepthTexture {
    return _isDepthTexture;
}
@end

@interface NVMTLReflectionArgument
    : MTLArgument <MTLBinding, MTLBufferBinding, MTLTextureBinding, MTLThreadgroupBinding>
- (instancetype)initWithAirBinding:(const NVAirBinding *)binding;
- (instancetype)initInactiveBuffer:(NSUInteger)index;
- (instancetype)initWithName:(NSString *)name
                        type:(MTLBindingType)type
                      access:(MTLArgumentAccess)access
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
    MTLArgumentAccess _access;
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
                      access:(MTLArgumentAccess)access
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
    _alignment = binding && binding->alignment ? binding->alignment : 16u;
    _textureType = binding && binding->texture_dimension == 3   ? MTLTextureType3D
                   : binding && binding->texture_dimension == 1 ? MTLTextureType1D
                                                                : MTLTextureType2D;
    _index = binding ? static_cast<NSUInteger>(binding->slot) : 0u;
    _arrayLength = (binding && binding->array_size > 1u) ? static_cast<NSUInteger>(binding->array_size) : 0u;
    _bufferDataType = MTLDataTypeStruct;
    _bufferDataSize = binding ? static_cast<NSUInteger>(binding->elem_size) : 0u;
    _isDepthTexture = (binding && binding->is_depth_texture) ? YES : NO;
    _isConstantBuffer = (binding && binding->kind == NVAIR_BINDING_BUFFER && binding->address_space == 2u) ? YES : NO;
    if (binding && binding->tex_data_type == 1u) {
        _textureDataType = MTLDataTypeInt;
    } else if (binding && binding->tex_data_type == 2u) {
        _textureDataType = MTLDataTypeUInt;
    } else {
        _textureDataType = MTLDataTypeFloat;
    }
    if (!binding) {
        _type = MTLBindingTypeBuffer;
        _access = MTLArgumentAccessReadOnly;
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
        _access = MTLArgumentAccessWriteOnly;
        break;
    case NVAIR_ACCESS_READ_WRITE:
        _access = MTLArgumentAccessReadWrite;
        break;
    case NVAIR_ACCESS_READ:
    case NVAIR_ACCESS_SAMPLE:
    default:
        _access = MTLArgumentAccessReadOnly;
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
- (MTLArgumentAccess)access {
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

@interface NVMTLRenderPipelineReflectionImpl : MTLRenderPipelineReflection
- (instancetype)initWithVertexArguments:(NSArray<MTLArgument *> *)vertexArgs
                      fragmentArguments:(NSArray<MTLArgument *> *)fragmentArgs
                             usageFlags:(uint64_t)usageFlags;
@end

@implementation NVMTLRenderPipelineReflectionImpl {
    NSArray<MTLArgument *> *_vertexArguments;
    NSArray<MTLArgument *> *_fragmentArguments;
    uint64_t _usageFlags;
}

- (instancetype)initWithVertexArguments:(NSArray<MTLArgument *> *)vertexArgs
                      fragmentArguments:(NSArray<MTLArgument *> *)fragmentArgs
                             usageFlags:(uint64_t)usageFlags {
    self = [super init];
    if (!self) {
        return nil;
    }
    _vertexArguments = vertexArgs ? [vertexArgs copy] : @[];
    _fragmentArguments = fragmentArgs ? [fragmentArgs copy] : @[];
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
    return @[];
}
- (NSArray<id<MTLBinding>> *)meshBindings {
    return @[];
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

static NSArray<MTLArgument *> *buildArgumentsFromAirReflection(const NVAirReflection *refl) NS_RETURNS_RETAINED {
    if (!refl || refl->num_bindings == 0u) {
        return @[];
    }
    const uint32_t n = (refl->num_bindings <= NVAIR_MAX_BINDINGS) ? refl->num_bindings : NVAIR_MAX_BINDINGS;
    NSMutableArray<MTLArgument *> *args = [[NSMutableArray alloc] initWithCapacity:n];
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

static MTLComputePipelineReflection *computeReflectionFromAir(const NVAirShaderResult &result) {
    return [[NVMTLComputePipelineReflectionImpl alloc]
        initWithArguments:buildArgumentsFromAirReflection(&result.reflection)
               usageFlags:computeUsageFlags(result)];
}

static NSData *openCLMetadata(id<MTLFunction> function,
                              const NVAirReflection &refl,
                              NSUInteger count) NS_RETURNS_RETAINED;

static MTLComputePipelineReflection *openCLReflection(id<MTLFunction> function, const NVAirShaderResult &result) {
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
    if (magic == 0x8ef13c710ull) {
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

static dispatch_data_t reflectionFromBitcode(id bitcode, MTLFunctionType stage);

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

static MTLArgumentAccess airrAccessToMetal(uint8_t acc) {
    if (acc == 2u) {
        return MTLArgumentAccessWriteOnly;
    }
    if (acc == 3u) {
        return MTLArgumentAccessReadWrite;
    }
    return MTLArgumentAccessReadOnly;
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

static NVMTLReflectionStructType *decodeAirrStruct(const NVMTLAirReflectionHeader &h,
                                                   size_t nodesVec,
                                                   uint32_t nodeCount,
                                                   uint32_t nodeIdx,
                                                   unsigned depth) NS_RETURNS_RETAINED {
    if (depth > 16u || nodeIdx >= nodeCount) {
        return [[NVMTLReflectionStructType alloc] init];
    }
    const size_t node = h.target(nodesVec + 4u + static_cast<size_t>(nodeIdx) * 4u);
    const size_t kindField = h.field(node, 0u);
    if (!node || !kindField || h.read<uint32_t>(kindField) != 0x80001u) {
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
static NSArray<MTLArgument *> *_Nullable decodeAirrArguments(dispatch_data_t data,
                                                             MTLFunctionType stage,
                                                             NSString *_Nullable fnName) NS_RETURNS_RETAINED {
    if (!data) {
        return nil;
    }
    const void *base = nullptr;
    size_t size = 0u;
    dispatch_data_t mapped = dispatch_data_create_map(data, &base, &size);
    if (!mapped || !base || size < 8u) {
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

    NSMutableArray<MTLArgument *> *out = [[NSMutableArray alloc] initWithCapacity:numArgs];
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
        const uint32_t kind = h.read<uint32_t>(kindField);
        if (kind == 0x40000u) {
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
            const MTLArgumentAccess access =
                accField ? airrAccessToMetal(h.read<uint8_t>(accField)) : MTLArgumentAccessReadOnly;
            const uint8_t addrSpace = asField ? h.read<uint8_t>(asField) : 1u;
            const uint32_t dataSize = sizeField ? h.read<uint32_t>(sizeField) : 0u;
            const uint32_t align = (alignField && h.read<uint32_t>(alignField)) ? h.read<uint32_t>(alignField) : 16u;
            NSString *typeStr = airrReadString(h, payload, 10u);
            NSString *name = airrReadString(h, payload, 11u);

            if (addrSpace == 3u) {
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
            const BOOL isConst = (addrSpace == 2u) ? YES : NO;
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
        } else if (kind == 0x40001u) {
            const size_t idxField = h.field(payload, 1u);
            const size_t arrField = h.field(payload, 2u);
            const uint32_t slot = idxField ? h.read<uint32_t>(idxField) : 0u;
            const uint32_t rawArrLen = arrField ? h.read<uint32_t>(arrField) : 1u;
            NSString *name = airrReadString(h, payload, 4u);
            NVMTLReflectionArgument *arg = [[NVMTLReflectionArgument alloc] initWithName:name
                                                                                    type:MTLBindingTypeSampler
                                                                                  access:MTLArgumentAccessReadOnly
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
        } else if (kind == 0x40002u) {
            const size_t idxField = h.field(payload, 1u);
            const size_t arrField = h.field(payload, 2u);
            const size_t accField = h.field(payload, 3u);
            const uint32_t slot = idxField ? h.read<uint32_t>(idxField) : 0u;
            const uint32_t rawArrLen = arrField ? h.read<uint32_t>(arrField) : 1u;
            const MTLArgumentAccess access =
                accField ? airrAccessToMetal(h.read<uint8_t>(accField)) : MTLArgumentAccessReadOnly;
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

static NSArray<MTLArgument *> *_Nullable airrArgumentsForFunction(
    id<MTLFunction> _Nullable function, dispatch_data_t _Nullable existingData) NS_RETURNS_RETAINED {
    if (!function) {
        return nil;
    }
    if (existingData) {
        if (NSArray<MTLArgument *> *decoded = decodeAirrArguments(existingData, function.functionType, function.name)) {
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

static dispatch_data_t embeddedReflection(id<MTLFunction> function) {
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
    if (NSArray<MTLArgument *> *airrArgs = airrArgumentsForFunction(computeFunction, data)) {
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
    NSArray<MTLArgument *> *vArgs = airrArgumentsForFunction(descriptor.vertexFunction, vertex);
    NSArray<MTLArgument *> *fArgs = descriptor.fragmentFunction
                                        ? airrArgumentsForFunction(descriptor.fragmentFunction, fragment)
                                        : [[NSArray alloc] init];
    if (vArgs && fArgs) {
        return [[NVMTLRenderPipelineReflectionImpl alloc] initWithVertexArguments:vArgs
                                                                fragmentArguments:fArgs
                                                                       usageFlags:pso.reflectionUsageFlags];
    }
    return pso.synthesizedReflection;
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

static NSData *extractNSDataFromBitcodeObj(id obj) {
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
        if ([fn respondsToSelector:@selector(bitcodeData)]) {
            payload = extractNSDataFromBitcodeObj([spi bitcodeData]);
        }
        if ((!payload || payload.length == 0u) && [fn respondsToSelector:@selector(precompiledOutput)]) {
            payload = extractNSDataFromBitcodeObj([spi precompiledOutput]);
        }
        if ([fn respondsToSelector:@selector(functionConstantValues)]) {
            id fcvObj = [spi functionConstantValues];
            if ([fcvObj isKindOfClass:[MTLFunctionConstantValues class]]) {
                outConsts = extractFunctionConstants(static_cast<MTLFunctionConstantValues *>(fcvObj), fn);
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

static uint64_t computeFunctionHandleId(id<MTLFunction> fn) {
    if (!fn) {
        return 0ull;
    }
    NSData *payload = nil;
    BOOL isMetallib = NO;
    NSString *entryName = nil;
    std::vector<NVAirFunctionConstant> fconsts;
    extractFunctionPayload(fn, &payload, &isMetallib, &entryName, fconsts);
    (void)isMetallib;
    const char *cname = entryName.length > 0u ? entryName.UTF8String : "";
    return nvair_visible_function_id(cname,
                                     payload ? payload.bytes : nullptr,
                                     payload ? payload.length : 0u,
                                     fconsts.empty() ? nullptr : fconsts.data(),
                                     static_cast<uint32_t>(fconsts.size()));
}

@interface MTLComputePipelineDescriptor (NVMTLOpenCL)
@property(nonatomic, readonly) BOOL openCLModeEnabled;
@end

static BOOL usesOpenCL(MTLComputePipelineDescriptor *descriptor) {
    return [descriptor respondsToSelector:@selector(openCLModeEnabled)] && descriptor.openCLModeEnabled;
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
                                                 std::unordered_map<std::string, uint64_t> *_Nullable outLinkedNameToId,
                                                 uint8_t *_Nullable outCacheKey,
                                                 NSError *_Nullable *_Nullable error,
                                                 BOOL disableHwCbufs = NO,
                                                 BOOL nonuniform = NO,
                                                 BOOL openCL = NO) {
    if (!device || !fn) {
        return nullptr;
    }

    NVAirCompileOptions opts {};
    opts.cache_dir = device.shaderCacheDir;
    opts.max_total_threads_per_threadgroup = maxThreadsPerGroup;
    opts.disable_hw_cbufs = disableHwCbufs ? true : false;
    opts.nonuniform_dispatch = nonuniform;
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

    NSData *payload = nil;
    BOOL isMetallib = NO;
    NSString *entryName = nil;
    std::vector<NVAirFunctionConstant> fconsts;
    extractFunctionPayload(fn, &payload, &isMetallib, &entryName, fconsts);

    if (!payload || payload.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_PARSE_BITCODE
                                     userInfo:@ {NSLocalizedDescriptionKey : @"Function has no AIR bitcode payload"}];
        }
        return nullptr;
    }

    const BOOL isGLIR = [fn isKindOfClass:[NVMTLFunction class]] && static_cast<NVMTLFunction *>(fn).isGLIR;
    if (!isGLIR && entryName.length > 0u) {
        opts.entry_name = entryName.UTF8String;
    }
    if (!fconsts.empty()) {
        opts.function_constants = fconsts.data();
        opts.num_function_constants = static_cast<uint32_t>(fconsts.size());
    }

    NSMutableArray<NSData *> *linkedPayloads = [NSMutableArray array];
    NSMutableArray<NSString *> *linkedNames = [NSMutableArray array];
    std::vector<std::vector<NVAirFunctionConstant>> linkedConsts;
    std::vector<NVAirLinkedFunction> linkedEntries;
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
            BOOL lIsMetallib = NO;
            NSString *lname = nil;
            std::vector<NVAirFunctionConstant> lconsts;
            extractFunctionPayload(lf, &lpayload, &lIsMetallib, &lname, lconsts);
            (void)lIsMetallib;
            if (!lpayload || lpayload.length == 0u) {
                continue;
            }
            const char *cname = lname.length > 0u ? lname.UTF8String : "";
            const uint64_t fid = nvair_visible_function_id(cname,
                                                           lpayload.bytes,
                                                           lpayload.length,
                                                           lconsts.empty() ? nullptr : lconsts.data(),
                                                           static_cast<uint32_t>(lconsts.size()));
            if (lname.length > 0u && !seenFuncIds.insert(fid).second) {
                continue;
            }
            if (outLinkedNameToId && cname[0] != '\0' && outLinkedNameToId->find(cname) == outLinkedNameToId->end()) {
                (*outLinkedNameToId)[cname] = fid;
            }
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
                const uint64_t fid = nvair_visible_function_id(sl.name, mtlb.bytes, mtlb.length, nullptr, 0u);
                if (!seenFuncIds.insert(fid).second) {
                    continue;
                }
                if (outLinkedNameToId && outLinkedNameToId->find(sl.name) == outLinkedNameToId->end()) {
                    (*outLinkedNameToId)[sl.name] = fid;
                }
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
            [linkedNames addObject:@"__gld_builtins"];
            linkedConsts.emplace_back();
            NVAirLinkedFunction entry {};
            entry.name = linkedNames.lastObject.UTF8String;
            entry.bitcode = gldBc.bytes;
            entry.bitcode_size = gldBc.length;
            entry.function_id = nvair_visible_function_id("__gld_builtins", gldBc.bytes, gldBc.length, nullptr, 0u);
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

    const uint8_t *bytes = static_cast<const uint8_t *>(payload.bytes);
    if (!isMetallib && payload.length >= 4u && memcmp(bytes, "MTLB", 4u) == 0) {
        isMetallib = YES;
    }

    uint8_t cacheKey[32] {};
    const BOOL hasKey =
        (outCacheKey || binaryArchives.count) &&
        (nvair_compute_cache_key(
             device.airCompiler, payload.bytes, payload.length, isMetallib ? true : false, &opts, cacheKey) ==
         NVAIR_OK);
    if (hasKey && outCacheKey) {
        memcpy(outCacheKey, cacheKey, sizeof(cacheKey));
    }

    if (hasKey && binaryArchives.count > 0u) {
        for (id<MTLBinaryArchive> arch in binaryArchives) {
            if ([arch isKindOfClass:[NVMTLBinaryArchive class]]) {
                if (auto *hit = [static_cast<NVMTLBinaryArchive *>(arch) copyResultForKey:cacheKey]) {
                    return hit;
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

    return result;
}

static NVAirShaderResult *compileFunctionToAir(NVMTLDevice *device,
                                               id<MTLFunction> fn,
                                               MTLLinkedFunctions *_Nullable linkedFunctions,
                                               NSArray<id<MTLDynamicLibrary>> *_Nullable preloadedLibraries,
                                               NSArray<id<MTLBinaryArchive>> *_Nullable binaryArchives,
                                               MTLPipelineOption pipelineOptions,
                                               uint16_t maxThreadsPerGroup,
                                               std::unordered_map<std::string, uint64_t> *_Nullable outLinkedNameToId,
                                               uint8_t *_Nullable outCacheKey,
                                               NSError *_Nullable *_Nullable error,
                                               BOOL disableHwCbufs = NO,
                                               BOOL nonuniform = NO,
                                               BOOL openCL = NO,
                                               const uint16_t *_Nullable requiredSize = nullptr) {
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
                                  outLinkedNameToId,
                                  outCacheKey,
                                  error,
                                  disableHwCbufs,
                                  nonuniform,
                                  openCL);
}

static void copyReflectionHwCbufs(const NVAirReflection &refl, NVMTLStageHwCbufs *dst) {
    memset(dst, 0, sizeof(*dst));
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
    } else if (_functionType == static_cast<MTLFunctionType>(6)) {
        stage = NVAIR_STAGE_OBJECT;
    } else if (_functionType == static_cast<MTLFunctionType>(7)) {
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
    MTLComputePipelineReflection *reflection = computeReflectionFromAir(*res);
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

    std::vector<NVAirFunctionConstant> consts = extractFunctionConstants(constantValues, nil);
    const char *target = name.UTF8String;
    for (const NVAirMetallibEntry &e : _entries) {
        if (strcmp(e.name, target) == 0) {
            return static_cast<id<MTLFunction>>([[NVMTLFunction alloc]
                   initWithDevice:_nvDevice
                             name:name
                            stage:e.stage
                      bitcodeData:_metallibData
                       isMetallib:YES
                functionConstants:(consts.empty() ? nullptr : &consts)]);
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
    bool operator==(const NVMTLMeshWgKey &o) const {
        return obj[0] == o.obj[0] &&
               obj[1] == o.obj[1] &&
               obj[2] == o.obj[2] &&
               mesh[0] == o.mesh[0] &&
               mesh[1] == o.mesh[1] &&
               mesh[2] == o.mesh[2];
    }
};

struct NVMTLMeshVariantEntry {
    NVMTLMeshWgKey key;
    NVMTLRenderPipelineHW hw;
    NVMTLBuffer *objBuf;
    NVMTLBuffer *meshBuf;
};

@implementation NVMTLRenderPipelineState {
    NVMTLDevice *_nvDevice;
    NVMTLRenderPipelineHW _hwPipeline;
    NVMTLBuffer *_vertexShaderBuffer;
    NVMTLBuffer *_fragmentShaderBuffer;
    NVMTLBuffer *_objectShaderBuffer;
    NVMTLBuffer *_meshShaderBuffer;
    id<MTLFunction> _objectFunction;
    id<MTLFunction> _meshFunction;
    MTLLinkedFunctions *_objectLinkedFunctions;
    MTLLinkedFunctions *_meshLinkedFunctions;
    NSArray<id<MTLDynamicLibrary>> *_objectPreloadedLibraries;
    NSArray<id<MTLDynamicLibrary>> *_meshPreloadedLibraries;
    uint16_t _defaultObjWg[3];
    uint16_t _defaultMeshWg[3];
    BOOL _objFixedWg;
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
    NVMTLStageHwCbufs _objHwCbufs;
    NVMTLStageHwCbufs _meshHwCbufs;
    uint32_t _maxSlmBytesPerLane;
    uint32_t _maxCrsBytesPerWarp;
    uint64_t _icbTemplateGpuVa;
    MTLRenderPipelineDescriptor *_icbOrigDescriptor;
    std::mutex _icbNoHwCbufLock;
    NVMTLRenderPipelineState *_icbNoHwCbufVariant;
    BOOL _icbNoHwCbufAttempted;
    MTLRenderPipelineReflection *_synthesizedReflection;
    uint64_t _reflectionUsageFlags;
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
    return _objectShaderBuffer;
}
- (nullable NVMTLBuffer *)meshShaderBuffer {
    return _meshShaderBuffer;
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
    return &_objHwCbufs;
}
- (const NVMTLStageHwCbufs *)meshHwCbufs {
    return &_meshHwCbufs;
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
    if (!_icbNoHwCbufAttempted) {
        _icbNoHwCbufAttempted = YES;
        MTLRenderPipelineDescriptor *d = [_icbOrigDescriptor copy];
        d.supportIndirectCommandBuffers = YES;
        _icbNoHwCbufVariant = [[NVMTLRenderPipelineState alloc] initWithDevice:_nvDevice
                                                                    descriptor:d
                                                                       options:MTLPipelineOptionNone
                                                                         error:nil];
    }
    return _icbNoHwCbufVariant ? _icbNoHwCbufVariant : self;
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
    return 1024u;
}
- (NSUInteger)maxTotalThreadsPerMeshThreadgroup {
    return 1024u;
}
- (NSUInteger)objectThreadExecutionWidth {
    return 32u;
}
- (NSUInteger)meshThreadExecutionWidth {
    return 32u;
}
- (NSUInteger)maxTotalThreadgroupsPerMeshGrid {
    return 65535u;
}

- (const NVMTLRenderPipelineHW *)hwPipelineForObjectThreads:(MTLSize)objThreads
                                                meshThreads:(MTLSize)meshThreads
                                             outExtraBuffer:
                                                 (NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outExtraBuffer {
    if (outExtraBuffer) {
        *outExtraBuffer = _meshShaderBuffer ? _meshShaderBuffer : _objectShaderBuffer;
    }
    if (!_isMeshPipeline) {
        return &_hwPipeline;
    }

    NVMTLMeshWgKey key {};
    if (_hasObjectShader && !_objFixedWg && objThreads.width > 0u) {
        key.obj[0] = static_cast<uint16_t>(objThreads.width);
        key.obj[1] = static_cast<uint16_t>(objThreads.height ? objThreads.height : 1u);
        key.obj[2] = static_cast<uint16_t>(objThreads.depth ? objThreads.depth : 1u);
    } else {
        memcpy(key.obj, _defaultObjWg, sizeof(key.obj));
    }
    if (!_meshFixedWg && meshThreads.width > 0u) {
        key.mesh[0] = static_cast<uint16_t>(meshThreads.width);
        key.mesh[1] = static_cast<uint16_t>(meshThreads.height ? meshThreads.height : 1u);
        key.mesh[2] = static_cast<uint16_t>(meshThreads.depth ? meshThreads.depth : 1u);
    } else {
        memcpy(key.mesh, _defaultMeshWg, sizeof(key.mesh));
    }

    if (memcmp(key.obj, _defaultObjWg, sizeof(key.obj)) == 0 &&
        memcmp(key.mesh, _defaultMeshWg, sizeof(key.mesh)) == 0) {
        return &_hwPipeline;
    }

    std::lock_guard<std::mutex> lock(_meshVariantLock);
    for (const auto &v : _meshVariants) {
        if (v->key == key) {
            if (outExtraBuffer) {
                *outExtraBuffer = v->meshBuf ? v->meshBuf : v->objBuf;
            }
            return &v->hw;
        }
    }

    auto entry = std::make_unique<NVMTLMeshVariantEntry>();
    entry->key = key;
    entry->hw = _hwPipeline;
    entry->objBuf = _objectShaderBuffer;
    entry->meshBuf = _meshShaderBuffer;

    if (_hasObjectShader && _objectFunction && memcmp(key.obj, _defaultObjWg, sizeof(key.obj)) != 0) {
        NVAirShaderResult *os = compileFunctionToAirEx(_nvDevice,
                                                       _objectFunction,
                                                       _objectLinkedFunctions,
                                                       _objectPreloadedLibraries,
                                                       nil,
                                                       MTLPipelineOptionNone,
                                                       0u,
                                                       key.obj,
                                                       NO,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       nil);
        if (os) {
            if (os->slm_size > _maxSlmBytesPerLane)
                _maxSlmBytesPerLane = os->slm_size;
            if (os->crs_size > _maxCrsBytesPerWarp)
                _maxCrsBytesPerWarp = os->crs_size;
            NVMTLShaderCodeSlice slice = [_nvDevice uploadShaderResult:os includeSph:YES];
            const uint32_t smem = os->smem_size;
            const uint32_t psmem = os->task_payload_smem_size;
            const uint16_t lsz = os->local_size[0] ? os->local_size[0] : 32u;
            nvair_result_destroy(os);
            if (slice.valid) {
                entry->hw.object_shader.hdr_gpu_va = slice.gpuVa;
                entry->hw.object_shader.rodata_gpu_va = slice.rodataGpuVa;
                entry->hw.object_shader.total_size = slice.totalSize;
                entry->hw.object_shader.num_gprs = slice.numGprs;
                entry->hw.object_shader.local_size = lsz;
                entry->hw.object_shader.smem_size = smem;
                entry->hw.object_shader.payload_smem_size = psmem;
                entry->objBuf = slice.backingBuffer;
            }
        }
    }

    if (_meshFunction && memcmp(key.mesh, _defaultMeshWg, sizeof(key.mesh)) != 0) {
        NVAirShaderResult *ms = compileFunctionToAirEx(_nvDevice,
                                                       _meshFunction,
                                                       _meshLinkedFunctions,
                                                       _meshPreloadedLibraries,
                                                       nil,
                                                       MTLPipelineOptionNone,
                                                       0u,
                                                       key.mesh,
                                                       _hasObjectShader,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       nil);
        if (ms) {
            if (ms->slm_size > _maxSlmBytesPerLane)
                _maxSlmBytesPerLane = ms->slm_size;
            if (ms->crs_size > _maxCrsBytesPerWarp)
                _maxCrsBytesPerWarp = ms->crs_size;
            NVMTLShaderCodeSlice slice = [_nvDevice uploadShaderResult:ms includeSph:YES];
            const uint32_t smem = ms->smem_size;
            const uint16_t lsz = ms->local_size[0] ? ms->local_size[0] : 32u;
            const bool hasGs = ms->has_gs_sph;
            const uint8_t topo = ms->mesh_topology;
            const uint16_t mv = ms->mesh_max_vertices;
            const uint16_t mp = ms->mesh_max_primitives;
            const bool wLayer = ms->writes_layer;
            const bool wPsize = ms->writes_point_size;
            const uint8_t clipEn = ms->clip_enable;
            const uint8_t cullEn = ms->cull_enable;
            nvair_result_destroy(ms);
            if (slice.valid) {
                entry->hw.mesh_shader.hdr_gpu_va = slice.gpuVa;
                entry->hw.mesh_shader.rodata_gpu_va = slice.rodataGpuVa;
                entry->hw.mesh_shader.gs_hdr_gpu_va = slice.gsHdrGpuVa;
                entry->hw.mesh_shader.has_gs_sph = hasGs && (slice.gsHdrGpuVa != 0u);
                entry->hw.mesh_shader.total_size = slice.totalSize;
                entry->hw.mesh_shader.num_gprs = slice.numGprs;
                entry->hw.mesh_shader.local_size = lsz;
                entry->hw.mesh_shader.smem_size = smem;
                entry->hw.mesh_shader.mesh_topology = topo;
                entry->hw.mesh_shader.max_vertices = mv;
                entry->hw.mesh_shader.max_primitives = mp;
                entry->hw.mesh_shader.writes_layer = wLayer;
                entry->hw.mesh_shader.writes_point_size = wPsize;
                entry->hw.mesh_shader.clip_enable = clipEn;
                entry->hw.mesh_shader.cull_enable = cullEn;
                entry->meshBuf = slice.backingBuffer;
            }
        }
    }

    const NVMTLRenderPipelineHW *ret = &entry->hw;
    if (outExtraBuffer) {
        *outExtraBuffer = entry->meshBuf ? entry->meshBuf : entry->objBuf;
    }
    _meshVariants.push_back(std::move(entry));
    return ret;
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
    if (!device || !descriptor) {
        return nil;
    }

    self = [super initWithDevice:device pipelineStateDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    memset(&_hwPipeline, 0, sizeof(_hwPipeline));
    memset(_vsInlineSamplers, 0, sizeof(_vsInlineSamplers));
    memset(_fsInlineSamplers, 0, sizeof(_fsInlineSamplers));
    memset(_objInlineSamplers, 0, sizeof(_objInlineSamplers));
    memset(_meshInlineSamplers, 0, sizeof(_meshInlineSamplers));
    _maxSlmBytesPerLane = 0u;
    _maxCrsBytesPerWarp = 0u;
    _isMeshPipeline = NO;
    _hasObjectShader = NO;

    NSArray<id<MTLBinaryArchive>> *archives = descriptor.binaryArchives;
    const BOOL disableHwCbufs = descriptor.supportIndirectCommandBuffers ? YES : NO;
    const BOOL wantReflection = ((options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo)) != 0);
    NVAirReflection vsReflCopy {};
    NVAirReflection fsReflCopy {};
    BOOL hasVsRefl = NO;
    BOOL hasFsRefl = NO;
    std::vector<NVAirStageIO> vsOutputs;
    if (descriptor.vertexFunction) {
        MTLLinkedFunctions *vLinked =
            [descriptor respondsToSelector:@selector(vertexLinkedFunctions)] ? descriptor.vertexLinkedFunctions : nil;
        NSArray<id<MTLDynamicLibrary>> *vPreloaded = [descriptor respondsToSelector:@selector(vertexPreloadedLibraries)]
                                                         ? descriptor.vertexPreloadedLibraries
                                                         : nil;
        NVAirShaderResult *vs = compileFunctionToAir(device,
                                                     descriptor.vertexFunction,
                                                     vLinked,
                                                     vPreloaded,
                                                     archives,
                                                     options,
                                                     0u,
                                                     nullptr,
                                                     nullptr,
                                                     error,
                                                     disableHwCbufs);
        if (!vs) {
            return nil;
        }
        copyReflectionHwCbufs(vs->reflection, &_vsHwCbufs);
        if (wantReflection) {
            vsReflCopy = vs->reflection;
            hasVsRefl = YES;
        }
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
        NVMTLShaderCodeSlice slice = [device uploadShaderResult:vs includeSph:YES];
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
    }

    if (descriptor.fragmentFunction) {
        MTLLinkedFunctions *fLinked = nil;
        if (@available(macOS 14.0, *)) {
            fLinked = descriptor.fragmentLinkedFunctions;
        }
        NSArray<id<MTLDynamicLibrary>> *fPreloaded =
            [descriptor respondsToSelector:@selector(fragmentPreloadedLibraries)]
                ? descriptor.fragmentPreloadedLibraries
                : nil;
        NVAirShaderResult *fs = compileFunctionToAirEx(device,
                                                       descriptor.fragmentFunction,
                                                       fLinked,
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
        if (wantReflection) {
            fsReflCopy = fs->reflection;
            hasFsRefl = YES;
        }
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

        NVMTLShaderCodeSlice slice = [device uploadShaderResult:fs includeSph:YES];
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

    if (wantReflection && (hasVsRefl || hasFsRefl)) {
        _synthesizedReflection = [[NVMTLRenderPipelineReflectionImpl alloc]
            initWithVertexArguments:hasVsRefl ? buildArgumentsFromAirReflection(&vsReflCopy) : @[]
                  fragmentArguments:hasFsRefl ? buildArgumentsFromAirReflection(&fsReflCopy) : @[]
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
                reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, logicOpSel) & 0xfu);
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
    _hwPipeline.sample_count = static_cast<uint32_t>(descriptor.rasterSampleCount ? descriptor.rasterSampleCount : 1u);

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

        uint8_t mask = 0u;
        if (att.writeMask & MTLColorWriteMaskRed)
            mask |= 0x1u;
        if (att.writeMask & MTLColorWriteMaskGreen)
            mask |= 0x2u;
        if (att.writeMask & MTLColorWriteMaskBlue)
            mask |= 0x4u;
        if (att.writeMask & MTLColorWriteMaskAlpha)
            mask |= 0x8u;
        dst->write_mask = mask;
    }
    _hwPipeline.color_count = colorCount ? colorCount : 1u;

    MTLVertexDescriptor *vd = descriptor.vertexDescriptor;
    if (vd) {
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
                _hwPipeline.vertex_streams[b].stride = static_cast<uint32_t>(ld.stride);
                _hwPipeline.vertex_streams[b].per_instance = (ld.stepFunction == MTLVertexStepFunctionPerInstance);
                _hwPipeline.vertex_streams[b].divisor = static_cast<uint32_t>(ld.stepRate ? ld.stepRate : 1u);
            }
        }
    }

    NVMTLGpuSlabAlloc tmpl = [device allocPersistentGpuBytes:NV_ICB_RENDER_TMPL_BYTES align:256u];
    if (tmpl.valid && tmpl.cpuPtr && tmpl.gpuVa != 0u) {
        uint8_t *dst = static_cast<uint8_t *>(tmpl.cpuPtr);
        memset(dst, 0, NV_ICB_RENDER_TMPL_BYTES);
        uint32_t *dwBuf = reinterpret_cast<uint32_t *>(dst + NV_ICB_RENDER_TMPL_DWORDS_OFF);
        NVMTLPushBuf tmpPb {};
        nvmtl_push_init(&tmpPb, dwBuf, NV_ICB_RENDER_TMPL_MAX_DWORDS, tmpl.gpuVa + NV_ICB_RENDER_TMPL_DWORDS_OFF);
        if (nvmtl_emit_render_pipeline(device.hwInfo, &tmpPb, &_hwPipeline)) {
            uint32_t dwCnt = static_cast<uint32_t>(nvmtl_push_dwords(&tmpPb));
            memcpy(dst + NV_ICB_RENDER_TMPL_DW_COUNT_OFF, &dwCnt, sizeof(dwCnt));
        }
        uint32_t streamMask = 0u;
        uint32_t strides[16] {};
        for (uint32_t b = 0u; b < NVMTL_MAX_VERTEX_STREAMS && b < 16u; ++b) {
            if (_hwPipeline.vertex_streams[b].enabled) {
                streamMask |= (1u << b);
                strides[b] = _hwPipeline.vertex_streams[b].stride;
            }
        }
        memcpy(dst + NV_ICB_RENDER_TMPL_STRM_MASK_OFF, &streamMask, sizeof(streamMask));
        memcpy(dst + NV_ICB_RENDER_TMPL_STRIDES_OFF, strides, sizeof(strides));
        _icbTemplateGpuVa = tmpl.gpuVa;
    }
    if (!disableHwCbufs && (_vsHwCbufs.num_cbufs > 0u || _fsHwCbufs.num_cbufs > 0u)) {
        _icbOrigDescriptor = [descriptor copy];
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

    self = [super initWithDevice:device
        meshRenderPipelineStateDescriptor:descriptor
               objectThreadExecutionWidth:32u
                 meshThreadExecutionWidth:32u
          maxTotalThreadgroupsPerMeshGrid:65535u];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    memset(&_hwPipeline, 0, sizeof(_hwPipeline));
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
        _objectLinkedFunctions = descriptor.objectLinkedFunctions;
        _meshLinkedFunctions = descriptor.meshLinkedFunctions;
    }
    SEL objPreSel = sel_registerName("objectPreloadedLibraries");
    if ([descriptor respondsToSelector:objPreSel]) {
        _objectPreloadedLibraries = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(descriptor, objPreSel);
    }
    SEL meshPreSel = sel_registerName("meshPreloadedLibraries");
    if ([descriptor respondsToSelector:meshPreSel]) {
        _meshPreloadedLibraries = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(descriptor, meshPreSel);
    }
    _defaultObjWg[0] = 32u;
    _defaultObjWg[1] = 1u;
    _defaultObjWg[2] = 1u;
    _defaultMeshWg[0] = 32u;
    _defaultMeshWg[1] = 1u;
    _defaultMeshWg[2] = 1u;

    NSArray<id<MTLBinaryArchive>> *archives = nil;
    if (@available(macOS 15.0, *)) {
        if ([descriptor respondsToSelector:@selector(binaryArchives)]) {
            archives = descriptor.binaryArchives;
        }
    }
    BOOL disableHwCbufs = NO;
    if (@available(macOS 14.0, *)) {
        if ([descriptor respondsToSelector:@selector(supportIndirectCommandBuffers)]) {
            disableHwCbufs = descriptor.supportIndirectCommandBuffers;
        }
    }
    if (descriptor.objectFunction) {
        NVAirShaderResult *os = compileFunctionToAirEx(device,
                                                       descriptor.objectFunction,
                                                       _objectLinkedFunctions,
                                                       _objectPreloadedLibraries,
                                                       archives,
                                                       options,
                                                       0u,
                                                       nullptr,
                                                       NO,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       error,
                                                       disableHwCbufs);
        if (!os) {
            return nil;
        }
        copyReflectionHwCbufs(os->reflection, &_objHwCbufs);
        _objFixedWg = os->reflection.has_fixed_workgroup_size ? YES : NO;
        if (_objFixedWg && os->reflection.workgroup_size[0] > 0u) {
            memcpy(_defaultObjWg, os->reflection.workgroup_size, sizeof(_defaultObjWg));
        }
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

        const uint32_t objSmem = os->smem_size;
        const uint32_t objPayloadSmem = os->task_payload_smem_size;
        const uint16_t objLocal = os->local_size[0] ? os->local_size[0] : 32u;
        NVMTLShaderCodeSlice slice = [device uploadShaderResult:os includeSph:YES];
        nvair_result_destroy(os);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.object_shader.enabled = true;
        _hwPipeline.object_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.object_shader.rodata_gpu_va = slice.rodataGpuVa;
        _hwPipeline.object_shader.total_size = slice.totalSize;
        _hwPipeline.object_shader.num_gprs = slice.numGprs;
        _hwPipeline.object_shader.local_size = objLocal;
        _hwPipeline.object_shader.smem_size = objSmem;
        _hwPipeline.object_shader.payload_smem_size = objPayloadSmem;
        _objectShaderBuffer = slice.backingBuffer;
    }

    std::vector<NVAirStageIO> meshOutputs;
    uint32_t meshPrimOmap[4] {};
    {
        NVAirShaderResult *ms = compileFunctionToAirEx(device,
                                                       descriptor.meshFunction,
                                                       _meshLinkedFunctions,
                                                       _meshPreloadedLibraries,
                                                       archives,
                                                       options,
                                                       0u,
                                                       nullptr,
                                                       _hasObjectShader,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       error,
                                                       disableHwCbufs);
        if (!ms) {
            return nil;
        }
        copyReflectionHwCbufs(ms->reflection, &_meshHwCbufs);
        _meshFixedWg = ms->reflection.has_fixed_workgroup_size ? YES : NO;
        if (_meshFixedWg && ms->reflection.workgroup_size[0] > 0u) {
            memcpy(_defaultMeshWg, ms->reflection.workgroup_size, sizeof(_defaultMeshWg));
        }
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

        const bool msWritesLayer = ms->writes_layer;
        const bool msWritesPsize = ms->writes_point_size;
        const uint8_t msClipEnable = ms->clip_enable;
        const uint8_t msCullEnable = ms->cull_enable;
        const bool msHasGs = ms->has_gs_sph;
        const uint8_t msTopo = ms->mesh_topology;
        const uint16_t msMaxV = ms->mesh_max_vertices;
        const uint16_t msMaxP = ms->mesh_max_primitives;
        const uint32_t msSmem = ms->smem_size;
        const uint16_t msLocal = ms->local_size[0] ? ms->local_size[0] : 32u;
        NVMTLShaderCodeSlice slice = [device uploadShaderResult:ms includeSph:YES];
        nvair_result_destroy(ms);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.mesh_shader.enabled = true;
        _hwPipeline.mesh_shader.writes_layer = msWritesLayer;
        _hwPipeline.mesh_shader.writes_point_size = msWritesPsize;
        _hwPipeline.mesh_shader.clip_enable = msClipEnable;
        _hwPipeline.mesh_shader.cull_enable = msCullEnable;
        _hwPipeline.mesh_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.mesh_shader.rodata_gpu_va = slice.rodataGpuVa;
        _hwPipeline.mesh_shader.gs_hdr_gpu_va = slice.gsHdrGpuVa;
        _hwPipeline.mesh_shader.has_gs_sph = msHasGs && (slice.gsHdrGpuVa != 0u);
        _hwPipeline.mesh_shader.total_size = slice.totalSize;
        _hwPipeline.mesh_shader.num_gprs = slice.numGprs;
        _hwPipeline.mesh_shader.local_size = msLocal;
        _hwPipeline.mesh_shader.smem_size = msSmem;
        _hwPipeline.mesh_shader.mesh_topology = msTopo;
        _hwPipeline.mesh_shader.max_vertices = msMaxV;
        _hwPipeline.mesh_shader.max_primitives = msMaxP;
        _meshShaderBuffer = slice.backingBuffer;
    }

    if (descriptor.fragmentFunction) {
        MTLLinkedFunctions *fLinked = nil;
        if (@available(macOS 14.0, *)) {
            fLinked = descriptor.fragmentLinkedFunctions;
        }
        NSArray<id<MTLDynamicLibrary>> *fPreloaded = nil;
        SEL fragPreSel = sel_registerName("fragmentPreloadedLibraries");
        if ([descriptor respondsToSelector:fragPreSel]) {
            fPreloaded = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(descriptor, fragPreSel);
        }
        NVAirShaderResult *fs = compileFunctionToAirEx(device,
                                                       descriptor.fragmentFunction,
                                                       fLinked,
                                                       fPreloaded,
                                                       archives,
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
        copyReflectionHwCbufs(fs->reflection, &_fsHwCbufs);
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

        NVMTLShaderCodeSlice slice = [device uploadShaderResult:fs includeSph:YES];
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
                reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, logicOpSel) & 0xfu);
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
    _hwPipeline.sample_count = static_cast<uint32_t>(descriptor.rasterSampleCount ? descriptor.rasterSampleCount : 1u);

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

        uint8_t mask = 0u;
        if (att.writeMask & MTLColorWriteMaskRed)
            mask |= 0x1u;
        if (att.writeMask & MTLColorWriteMaskGreen)
            mask |= 0x2u;
        if (att.writeMask & MTLColorWriteMaskBlue)
            mask |= 0x4u;
        if (att.writeMask & MTLColorWriteMaskAlpha)
            mask |= 0x8u;
        dst->write_mask = mask;
    }
    _hwPipeline.color_count = colorCount ? colorCount : 1u;

    return self;
}

- (nullable id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function stage:(MTLRenderStages)stage {
    (void)stage;
    if (!function || !_nvDevice) {
        return nil;
    }
    const uint64_t fid = computeFunctionHandleId(function);
    return static_cast<id<MTLFunctionHandle>>([[NVMTLFunctionHandle alloc] initWithFunctionType:function.functionType
                                                                                           name:function.name
                                                                                         device:_nvDevice
                                                                                     functionId:fid]);
}

- (nullable id<MTLFunctionHandle>)vertexFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageVertex];
}

- (nullable id<MTLFunctionHandle>)fragmentFunctionHandleWithFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function stage:MTLRenderStageFragment];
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
    (void)stage;
    return [_nvDevice newVisibleFunctionTableWithDescriptor:descriptor];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromVertexStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageVertex];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromFragmentStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStageFragment];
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
    uint32_t maxWarps = (res && res->max_warps_per_sm > 0u) ? static_cast<uint32_t>(res->max_warps_per_sm) : 32u;
    uint32_t maxThreads = maxWarps * 32u;
    if (res && res->smem_scratch_per_thread > 0u && maxTgMem > 0u) {
        uint32_t maxBySmem = static_cast<uint32_t>(maxTgMem / res->smem_scratch_per_thread) & ~31u;
        if (maxBySmem < maxThreads) {
            maxThreads = maxBySmem;
        }
    }
    if (maxThreads > 1024u) {
        maxThreads = 1024u;
    }
    if (maxThreads < 32u) {
        maxThreads = 32u;
    }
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
    for (uint32_t bi = 0u; bi < numBindings; ++bi) {
        const NVAirBinding &b = res->reflection.bindings[bi];
        const uint8_t acc = airAccessToBindingMask(b.access, b.address_space);
        const uint32_t count = b.array_size ? b.array_size : 1u;
        if (b.kind == NVAIR_BINDING_BUFFER || b.kind == NVAIR_BINDING_INDIRECT_BUFFER) {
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
    if (maximum > 1024u ||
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
static void nonuniformArchiveKey(const uint8_t primary[32], uint8_t key[32]) { nvair_sha256(primary, 32u, key); }

static bool compatibleSingleWarpResult(const NVAirShaderResult *primary, const NVAirShaderResult *candidate) {
    if (!candidate ||
        candidate->stage != NVAIR_STAGE_COMPUTE ||
        candidate->smem_scratch_per_thread != 2u * primary->smem_scratch_per_thread ||
        candidate->slm_size ||
        candidate->num_gprs >= primary->num_gprs) {
        return false;
    }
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

struct NVMTLComputeVariant {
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
    id<MTLFunction> _computeFunction;
    MTLLinkedFunctions *_linkedFunctions;
    NSArray<id<MTLDynamicLibrary>> *_preloadedLibraries;
    std::unordered_map<std::string, uint64_t> _linkedNameToId;
    NVAirShaderResult *_airResult;
    NVMTLComputeBindingSummary _bindingSummary;
    NVMTLShaderCodeSlice _codeSlice;
    NVMTLBuffer *_shaderBuffer;
    uint32_t _inlineSamplers[NV_ROOT_CBUF_MAX_INLINE_SAMPLERS];
    NSUInteger _maxTotalThreadsPerThreadgroup;
    std::once_flag _nonuniformOnce;
    NVMTLComputeVariant _singleWarp;
    NVMTLComputeVariant _nonuniform;
    BOOL _disableHwCbufs;
    BOOL _openCL;
    uint64_t _icbTemplateGpuVa;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (MTLComputePipelineReflection *)reflectionWithOptions:(MTLPipelineOption)options {
    if (!(options & (MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo))) {
        return nil;
    }
    if (_openCL) {
        return _airResult ? openCLReflection(_computeFunction, *_airResult) : nil;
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
    return 32u;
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

- (BOOL)prepareNonuniformVariant {
    std::call_once(_nonuniformOnce, [self] {
        NVMTLComputeVariant &variant = self->_nonuniform;
        if (!variant.result && self->_computeFunction) {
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
                                                  self->_openCL);
        }
        if (variant.result) {
            variant.slice = [self->_nvDevice uploadShaderResult:variant.result includeSph:NO];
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
        if (![self prepareNonuniformVariant] ||
            totalThreads > computeMaxThreadsForResult(_nonuniform.result, [_nvDevice maxThreadgroupMemoryLength])) {
            return nullptr;
        }
        variant = &_nonuniform;
    } else if (totalThreads <= 32u && _singleWarp.slice.valid) {
        variant = &_singleWarp;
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
    _codeSlice = [device uploadShaderResult:_airResult includeSph:NO];
    if (!_codeSlice.valid)
        return fail(NVAIR_ERR_OUT_OF_MEMORY, @"Cannot upload compute shader code");
    buildComputeBindingSummary(_airResult, &_bindingSummary);
    _shaderBuffer = _codeSlice.backingBuffer;
    return YES;
}

- (BOOL)buildComputeTemplate {
    // A GPU-written command can select either a full grid or any of its edge boxes.
    const bool fixed = _airResult->reflection.has_fixed_workgroup_size;
    if (!fixed && ![self prepareNonuniformVariant]) {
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
    _icbTemplateGpuVa = [_nvDevice publishComputeTemplate:&data shader:res];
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
    _computeFunction = function;
    _linkedFunctions = desc.linkedFunctions;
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
    uint16_t reqMaxThreads, requiredSize[3];
    if (!computeThreadgroupRequirements(desc, reqMaxThreads, requiredSize, error)) {
        return nil;
    }
    _openCL = usesOpenCL(desc);
    _disableHwCbufs = desc.supportIndirectCommandBuffers;
    _airResult = compileFunctionToAir(device,
                                      function,
                                      desc.linkedFunctions,
                                      _preloadedLibraries,
                                      desc.binaryArchives,
                                      options,
                                      reqMaxThreads,
                                      &_linkedNameToId,
                                      nullptr,
                                      error,
                                      _disableHwCbufs,
                                      NO,
                                      _openCL,
                                      requiredSize);
    if (!_airResult) {
        return nil;
    }
    if (![self finalizeComputeResultWithDevice:device reqMaxThreads:reqMaxThreads error:error]) {
        return nil;
    }
    if (_airResult->prefer_unsplit_single_warp &&
        !_airResult->reflection.has_fixed_workgroup_size &&
        !_bindingSummary.tgBindMask &&
        _linkedNameToId.empty() &&
        !_preloadedLibraries &&
        !desc.binaryArchives.count &&
        !(options & MTLPipelineOptionFailOnBinaryArchiveMiss)) {
        NVAirShaderResult *candidate = compileFunctionToAir(device,
                                                            function,
                                                            nil,
                                                            nil,
                                                            nil,
                                                            MTLPipelineOptionNone,
                                                            32u,
                                                            nullptr,
                                                            nullptr,
                                                            nil,
                                                            _disableHwCbufs,
                                                            NO,
                                                            _openCL,
                                                            requiredSize);
        if (compatibleSingleWarpResult(_airResult, candidate)) {
            _singleWarp.slice = [device uploadShaderResult:candidate includeSph:NO];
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
        (options & MTLPipelineOptionFailOnBinaryArchiveMiss) &&
        !_nonuniform.result) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorUnexpectedElement
                                     userInfo:@{NSLocalizedDescriptionKey : @"Missing indirect compute grid variant"}];
        }
        return nil;
    }
    if (desc.supportIndirectCommandBuffers && ![self buildComputeTemplate]) {
        if (error) {
            *error = [NSError
                errorWithDomain:@"NVMTLDriver"
                           code:NVAIR_ERR_UNSUPPORTED_IR
                       userInfo:@{NSLocalizedDescriptionKey : @"Cannot prepare the indirect compute pipeline"}];
        }
        return nil;
    }
    return self;
}

- (BOOL)loadNonuniformVariantFromArchive:(NVMTLBinaryArchive *)archive {
    uint8_t key[32] {};
    nonuniformArchiveKey(_airResult->cache_key, key);
    NVAirShaderResult *res = [archive copyResultForKey:key];
    if (!res || res->stage != NVAIR_STAGE_COMPUTE) {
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
    if (!function || !_nvDevice) {
        return nil;
    }
    const uint64_t fid = computeFunctionHandleId(function);
    return static_cast<id<MTLFunctionHandle>>([[NVMTLFunctionHandle alloc] initWithFunctionType:function.functionType
                                                                                           name:function.name
                                                                                         device:_nvDevice
                                                                                     functionId:fid]);
}

- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTLFunction>)function {
    return [self functionHandleWithFunction:function];
}

- (nullable id<MTLFunctionHandle>)functionHandleWithName:(NSString *)name {
    if (!name || !_nvDevice) {
        return nil;
    }
    uint64_t fid = 0ull;
    auto it = _linkedNameToId.find(name.UTF8String);
    if (it != _linkedNameToId.end()) {
        fid = it->second;
    } else {
        fid = nvair_visible_function_id(name.UTF8String, nullptr, 0u, nullptr, 0u);
    }
    return static_cast<id<MTLFunctionHandle>>([[NVMTLFunctionHandle alloc] initWithFunctionType:MTLFunctionTypeVisible
                                                                                           name:name
                                                                                         device:_nvDevice
                                                                                     functionId:fid]);
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor {
    return [_nvDevice newVisibleFunctionTableWithDescriptor:descriptor];
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithAdditionalBinaryFunctions:(NSArray<id<MTLFunction>> *)functions
                                                   error:(NSError *_Nullable *_Nullable)error {
    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = _computeFunction;
    desc.supportIndirectCommandBuffers = self.supportIndirectCommandBuffers;
    desc.maxTotalThreadsPerThreadgroup = _maxTotalThreadsPerThreadgroup;
    if (@available(macOS 26.0, *)) {
        desc.requiredThreadsPerThreadgroup = self.requiredThreadsPerThreadgroup;
    }
    if (_preloadedLibraries.count > 0u) {
        desc.preloadedLibraries = _preloadedLibraries;
    }
    MTLLinkedFunctions *lf = _linkedFunctions ? [_linkedFunctions copy] : [[MTLLinkedFunctions alloc] init];
    NSMutableArray<id<MTLFunction>> *merged = [NSMutableArray array];
    if (lf.functions.count > 0u) {
        [merged addObjectsFromArray:lf.functions];
    }
    if (functions.count > 0u) {
        [merged addObjectsFromArray:functions];
    }
    lf.functions = merged;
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

static constexpr uint32_t kNVBinaryArchiveMagic = 0x4142564Eu; // "NVBA"
static constexpr uint32_t kNVBinaryArchiveVersion = 3u;

struct NVBinaryArchiveHeader {
    uint32_t magic;
    uint32_t version;
    uint8_t sm;
    uint8_t reserved[3];
    uint32_t entryCount;
};

struct NVBinaryArchiveEntry {
    uint8_t key[32];
    bool supportsNamedLookup;
    uint16_t maxThreads;
    std::string name;
    std::vector<uint8_t> blob;
};

static std::string keyToHexString(const uint8_t key[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0u; i < 32u; ++i) {
        out[i * 2u + 0u] = kHex[(key[i] >> 4) & 0xFu];
        out[i * 2u + 1u] = kHex[key[i] & 0xFu];
    }
    return out;
}

@implementation NVMTLBinaryArchive {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    NSUInteger _options;
    std::mutex _lock;
    std::unordered_map<std::string, NVBinaryArchiveEntry> _entries;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}
- (void)setLabel:(nullable NSString *)label {
    _label = [label copy];
}
- (NSUInteger)options {
    return _options;
}

- (BOOL)loadFromData:(NSData *)data error:(NSError *_Nullable *_Nullable)error {
    if (!data || data.length < sizeof(NVBinaryArchiveHeader)) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid or truncated binary archive"}];
        }
        return NO;
    }
    const uint8_t *ptr = static_cast<const uint8_t *>(data.bytes);
    const uint8_t *end = ptr + data.length;
    NVBinaryArchiveHeader hdr {};
    memcpy(&hdr, ptr, sizeof(hdr));
    ptr += sizeof(hdr);

    if (hdr.magic != kNVBinaryArchiveMagic || (hdr.version == 0u || hdr.version > kNVBinaryArchiveVersion)) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Unsupported binary archive format"}];
        }
        return NO;
    }
    if (hdr.sm != _nvDevice.hwInfo->sm) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : [NSString
                                             stringWithFormat:@"Binary archive SM%u does not match device SM%u",
                                                              hdr.sm,
                                                              _nvDevice.hwInfo->sm]
                                     }];
        }
        return NO;
    }

    std::unordered_map<std::string, NVBinaryArchiveEntry> loaded;
    const bool hasEntryFlags = hdr.version >= 2u;
    const size_t entryHeaderBytes = 32u + sizeof(uint32_t) * (hasEntryFlags ? 3u : 2u);
    for (uint32_t i = 0u; i < hdr.entryCount; ++i) {
        if (static_cast<size_t>(end - ptr) < entryHeaderBytes) {
            if (error) {
                *error =
                    [NSError errorWithDomain:MTLBinaryArchiveDomain
                                        code:MTLBinaryArchiveErrorInvalidFile
                                    userInfo:@{NSLocalizedDescriptionKey : @"Truncated binary archive entry header"}];
            }
            return NO;
        }
        NVBinaryArchiveEntry e {};
        memcpy(e.key, ptr, 32u);
        ptr += 32u;
        uint32_t nameLen = 0u;
        uint32_t blobLen = 0u;
        memcpy(&nameLen, ptr, sizeof(nameLen));
        ptr += sizeof(nameLen);
        memcpy(&blobLen, ptr, sizeof(blobLen));
        ptr += sizeof(blobLen);
        uint32_t flags = 0u;
        if (hasEntryFlags) {
            memcpy(&flags, ptr, sizeof(flags));
            ptr += sizeof(flags);
        }
        e.supportsNamedLookup = hdr.version == kNVBinaryArchiveVersion && (flags & 1u);
        e.maxThreads = static_cast<uint16_t>(flags >> 16);
        if ((flags & 0xfffeu) ||
            e.maxThreads > 1024u ||
            (e.maxThreads && !e.supportsNamedLookup) ||
            nameLen > 4096u ||
            blobLen == 0u ||
            static_cast<size_t>(end - ptr) < static_cast<size_t>(nameLen) + static_cast<size_t>(blobLen)) {
            if (error) {
                *error =
                    [NSError errorWithDomain:MTLBinaryArchiveDomain
                                        code:MTLBinaryArchiveErrorInvalidFile
                                    userInfo:@{NSLocalizedDescriptionKey : @"Corrupt binary archive entry payload"}];
            }
            return NO;
        }
        e.name.assign(reinterpret_cast<const char *>(ptr), nameLen);
        ptr += nameLen;
        // Name-only lookup has no AIR key to distinguish matrix capabilities within one SM.
        if (!_nvDevice.hwInfo->matrix_k) {
            const uint8_t usage = nvair_blob_matrix_usage(ptr, blobLen);
            if (usage == NVAIR_MATRIX_REQUIRED) {
                ptr += blobLen;
                continue;
            }
            if (usage != NVAIR_MATRIX_NONE) {
                e.supportsNamedLookup = false;
                e.maxThreads = 0;
            }
        }
        e.blob.assign(ptr, ptr + blobLen);
        ptr += blobLen;
        loaded[keyToHexString(e.key)] = std::move(e);
    }

    std::lock_guard<std::mutex> lock(_lock);
    _entries = std::move(loaded);
    return YES;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                options:(NSUInteger)options
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !descriptor) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid binary archive descriptor"}];
        }
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _options = options;

    if (descriptor.url) {
        NSError *readErr = nil;
        NSData *fileData = [NSData dataWithContentsOfURL:descriptor.url options:0 error:&readErr];
        if (!fileData) {
            if (error) {
                *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                             code:MTLBinaryArchiveErrorInvalidFile
                                         userInfo:@{
                                             NSLocalizedDescriptionKey : readErr.localizedDescription
                                                 ?: @"Unable to read binary archive file"
                                         }];
            }
            return nil;
        }
        if (![self loadFromData:fileData error:error]) {
            return nil;
        }
    }
    return self;
}

- (BOOL)storeCompiledResult:(const NVAirShaderResult *)result
                        key:(const uint8_t[32])key
                       name:(nullable NSString *)name
                      error:(NSError *_Nullable *_Nullable)error {
    return [self storeCompiledResult:result key:key name:name maxThreads:0u error:error];
}

- (BOOL)storeCompiledResult:(const NVAirShaderResult *)result
                        key:(const uint8_t[32])key
                       name:(nullable NSString *)name
                 maxThreads:(uint16_t)maxThreads
                      error:(NSError *_Nullable *_Nullable)error {
    if (!result ||
        !key ||
        result->sm != _nvDevice.hwInfo->sm ||
        (result->matrix_usage == NVAIR_MATRIX_REQUIRED && !_nvDevice.hwInfo->matrix_k)) {
        return NO;
    }
    uint8_t *blobPtr = nullptr;
    size_t blobSize = 0u;
    if (nvair_result_serialize(result, key, &blobPtr, &blobSize) != NVAIR_OK || !blobPtr || blobSize == 0u) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorCompilationFailure
                       userInfo:@{
                           NSLocalizedDescriptionKey : @"Failed to serialize compiled shader for binary archive"
                       }];
        }
        return NO;
    }
    NVBinaryArchiveEntry entry {};
    entry.supportsNamedLookup =
        name != nil && (result->matrix_usage == NVAIR_MATRIX_NONE || _nvDevice.hwInfo->matrix_k);
    entry.maxThreads = entry.supportsNamedLookup ? maxThreads : 0;
    memcpy(entry.key, key, 32u);
    entry.name = name ? name.UTF8String : "";
    entry.blob.assign(blobPtr, blobPtr + blobSize);
    nvair_free_blob(blobPtr);

    std::lock_guard<std::mutex> lock(_lock);
    _entries[keyToHexString(entry.key)] = std::move(entry);
    return YES;
}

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
        return compileFunctionToAir(_nvDevice,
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
                                    nonuniform ? nullptr : requiredSize);
    };
    uint8_t key[32] {};
    NVAirShaderResult *res = compile(false, key);
    if (!res) {
        return NO;
    }
    uint8_t edgeKey[32] {};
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
    std::vector<NVAirStageIO> vsOutputs;
    if (descriptor.vertexFunction) {
        MTLLinkedFunctions *vLinked =
            [descriptor respondsToSelector:@selector(vertexLinkedFunctions)] ? descriptor.vertexLinkedFunctions : nil;
        NSArray<id<MTLDynamicLibrary>> *vPreloaded = [descriptor respondsToSelector:@selector(vertexPreloadedLibraries)]
                                                         ? descriptor.vertexPreloadedLibraries
                                                         : nil;
        uint8_t key[32] {};
        NVAirShaderResult *vs = compileFunctionToAir(_nvDevice,
                                                     descriptor.vertexFunction,
                                                     vLinked,
                                                     vPreloaded,
                                                     descriptor.binaryArchives,
                                                     MTLPipelineOptionNone,
                                                     0u,
                                                     nullptr,
                                                     key,
                                                     error);
        if (!vs) {
            return NO;
        }
        for (uint32_t i = 0u; i < vs->reflection.num_stage_ios; ++i) {
            if (vs->reflection.stage_ios[i].is_output) {
                vsOutputs.push_back(vs->reflection.stage_ios[i]);
            }
        }
        BOOL ok = [self storeCompiledResult:vs key:key name:descriptor.vertexFunction.name error:error];
        nvair_result_destroy(vs);
        if (!ok) {
            return NO;
        }
    }
    if (descriptor.fragmentFunction) {
        MTLLinkedFunctions *fLinked = nil;
        if (@available(macOS 14.0, *)) {
            fLinked = descriptor.fragmentLinkedFunctions;
        }
        NSArray<id<MTLDynamicLibrary>> *fPreloaded =
            [descriptor respondsToSelector:@selector(fragmentPreloadedLibraries)]
                ? descriptor.fragmentPreloadedLibraries
                : nil;
        uint8_t key[32] {};
        NVAirShaderResult *fs = compileFunctionToAirEx(_nvDevice,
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
                                                       error);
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
    BOOL hasObj = (descriptor.objectFunction != nil);
    MTLLinkedFunctions *oLinked = nil;
    MTLLinkedFunctions *mLinked = nil;
    MTLLinkedFunctions *fLinked = nil;
    if (@available(macOS 14.0, *)) {
        oLinked = descriptor.objectLinkedFunctions;
        mLinked = descriptor.meshLinkedFunctions;
        fLinked = descriptor.fragmentLinkedFunctions;
    }
    NSArray<id<MTLBinaryArchive>> *binArchives = nil;
    if (@available(macOS 15.0, *)) {
        binArchives = descriptor.binaryArchives;
    }
    if (descriptor.objectFunction) {
        uint8_t key[32] {};
        NVAirShaderResult *os = compileFunctionToAirEx(_nvDevice,
                                                       descriptor.objectFunction,
                                                       oLinked,
                                                       nil,
                                                       binArchives,
                                                       MTLPipelineOptionNone,
                                                       0u,
                                                       nullptr,
                                                       NO,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       key,
                                                       error);
        if (!os) {
            return NO;
        }
        BOOL ok = [self storeCompiledResult:os key:key name:descriptor.objectFunction.name error:error];
        nvair_result_destroy(os);
        if (!ok) {
            return NO;
        }
    }
    std::vector<NVAirStageIO> meshOutputs;
    uint32_t meshPrimOmap[4] {};
    bool hasGs = false;
    {
        uint8_t key[32] {};
        NVAirShaderResult *ms = compileFunctionToAirEx(_nvDevice,
                                                       descriptor.meshFunction,
                                                       mLinked,
                                                       nil,
                                                       binArchives,
                                                       MTLPipelineOptionNone,
                                                       0u,
                                                       nullptr,
                                                       hasObj,
                                                       nullptr,
                                                       0u,
                                                       nullptr,
                                                       nullptr,
                                                       key,
                                                       error);
        if (!ms) {
            return NO;
        }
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
        BOOL ok = [self storeCompiledResult:ms key:key name:descriptor.meshFunction.name error:error];
        nvair_result_destroy(ms);
        if (!ok) {
            return NO;
        }
    }
    if (descriptor.fragmentFunction) {
        uint8_t key[32] {};
        NVAirShaderResult *fs = compileFunctionToAirEx(_nvDevice,
                                                       descriptor.fragmentFunction,
                                                       fLinked,
                                                       nil,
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
                                                       error);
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
    if (!descriptor || !library || !descriptor.name) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorCompilationFailure
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid function descriptor or library"}];
        }
        return NO;
    }
    id<MTLFunction> fn = nil;
    if (descriptor.constantValues) {
        fn = [library newFunctionWithName:descriptor.name constantValues:descriptor.constantValues error:error];
    } else {
        fn = [library newFunctionWithName:descriptor.name];
    }
    if (!fn) {
        if (error && !*error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorCompilationFailure
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : [NSString
                                             stringWithFormat:@"Function '%@' not found in library", descriptor.name]
                                     }];
        }
        return NO;
    }
    if (fn.functionType == MTLFunctionTypeKernel) {
        MTLComputePipelineDescriptor *compute = [[MTLComputePipelineDescriptor alloc] init];
        compute.computeFunction = fn;
        compute.binaryArchives = descriptor.binaryArchives;
        return [self addComputePipelineFunctionsWithDescriptor:compute error:error];
    }
    uint8_t key[32] {};
    NVAirShaderResult *res = compileFunctionToAir(
        _nvDevice, fn, nil, nil, descriptor.binaryArchives, MTLPipelineOptionNone, 0u, nullptr, key, error);
    if (!res) {
        return NO;
    }
    BOOL ok = [self storeCompiledResult:res key:key name:descriptor.name error:error];
    nvair_result_destroy(res);
    return ok;
}

- (BOOL)addLibraryWithDescriptor:(id)descriptor error:(NSError *_Nullable *_Nullable)error {
    if (!descriptor) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorCompilationFailure
                                     userInfo:@{NSLocalizedDescriptionKey : @"Nil library descriptor"}];
        }
        return NO;
    }
    SEL funcsSel = sel_registerName("functions");
    if ([descriptor respondsToSelector:funcsSel]) {
        NSArray<id<MTLFunction>> *funcs = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(descriptor, funcsSel);
        for (id<MTLFunction> fn in funcs) {
            if (fn.functionType == MTLFunctionTypeKernel) {
                MTLComputePipelineDescriptor *compute = [[MTLComputePipelineDescriptor alloc] init];
                compute.computeFunction = fn;
                if (![self addComputePipelineFunctionsWithDescriptor:compute error:error]) {
                    return NO;
                }
                continue;
            }
            uint8_t key[32] {};
            NVAirShaderResult *res =
                compileFunctionToAir(_nvDevice, fn, nil, nil, nil, MTLPipelineOptionNone, 0u, nullptr, key, error);
            if (!res) {
                return NO;
            }
            BOOL ok = [self storeCompiledResult:res key:key name:fn.name error:error];
            nvair_result_destroy(res);
            if (!ok) {
                return NO;
            }
        }
    }
    return YES;
}

- (BOOL)serializeToURL:(NSURL *)url options:(NSUInteger)options error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (!url) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Serialization URL must not be nil"}];
        }
        return NO;
    }

    NSMutableData *out = [NSMutableData data];
    {
        std::lock_guard<std::mutex> lock(_lock);
        NVBinaryArchiveHeader hdr {};
        hdr.magic = kNVBinaryArchiveMagic;
        hdr.version = kNVBinaryArchiveVersion;
        hdr.sm = _nvDevice.hwInfo->sm;
        hdr.entryCount = static_cast<uint32_t>(_entries.size());
        [out appendBytes:&hdr length:sizeof(hdr)];

        for (const auto &kv : _entries) {
            const NVBinaryArchiveEntry &e = kv.second;
            const uint32_t nameLen = static_cast<uint32_t>(e.name.size());
            const uint32_t blobLen = static_cast<uint32_t>(e.blob.size());
            [out appendBytes:e.key length:32u];
            [out appendBytes:&nameLen length:sizeof(nameLen)];
            [out appendBytes:&blobLen length:sizeof(blobLen)];
            const uint32_t flags = e.supportsNamedLookup ? 1u | (static_cast<uint32_t>(e.maxThreads) << 16) : 0u;
            [out appendBytes:&flags length:sizeof(flags)];
            if (nameLen > 0u) {
                [out appendBytes:e.name.data() length:nameLen];
            }
            if (blobLen > 0u) {
                [out appendBytes:e.blob.data() length:blobLen];
            }
        }
    }

    NSError *writeErr = nil;
    if (![out writeToURL:url options:NSDataWritingAtomic error:&writeErr]) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : writeErr.localizedDescription
                                             ?: @"Failed to write binary archive"
                                     }];
        }
        return NO;
    }
    return YES;
}

- (BOOL)serializeToURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    return [self serializeToURL:url options:0u error:error];
}

- (NSArray<NSString *> *)keys {
    std::lock_guard<std::mutex> lock(_lock);
    NSMutableArray<NSString *> *res = [NSMutableArray arrayWithCapacity:_entries.size()];
    for (const auto &kv : _entries) {
        [res addObject:[NSString stringWithUTF8String:kv.first.c_str()]];
    }
    return [res copy];
}

- (NSArray<NSString *> *)archiveFunctionIds {
    std::lock_guard<std::mutex> lock(_lock);
    NSMutableArray<NSString *> *res = [NSMutableArray arrayWithCapacity:_entries.size()];
    for (const auto &kv : _entries) {
        if (!kv.second.supportsNamedLookup) {
            continue;
        }
        const std::string &n = kv.second.name.empty() ? kv.first : kv.second.name;
        [res addObject:[NSString stringWithUTF8String:n.c_str()]];
    }
    return [res copy];
}

- (NSString *)formattedDescription:(NSUInteger)indent {
    (void)indent;
    std::lock_guard<std::mutex> lock(_lock);
    return [NSString stringWithFormat:@"<NVMTLBinaryArchive: label=%@ sm=%u entries=%zu>",
                                      _label ? _label : @"",
                                      _nvDevice.hwInfo->sm,
                                      _entries.size()];
}

- (void)storeComputePipelineDescriptor:(MTLComputePipelineDescriptor *)descriptor {
    [self addComputePipelineFunctionsWithDescriptor:descriptor error:nil];
}

- (void)storeRenderPipelineDescriptor:(MTLRenderPipelineDescriptor *)descriptor {
    [self addRenderPipelineFunctionsWithDescriptor:descriptor error:nil];
}

- (void)storeMeshRenderPipelineDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor {
    [self addMeshRenderPipelineFunctionsWithDescriptor:descriptor error:nil];
}

- (void)storeTileRenderPipelineDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor {
    (void)descriptor;
}

- (nullable id)pipelineCollection {
    return nil;
}
- (BOOL)enumerateArchivesFromBackingFile:(id)block {
    (void)block;
    return YES;
}
- (BOOL)enumerateArchivesFromPipelineCollection:(id)block {
    (void)block;
    return YES;
}
- (BOOL)recompileToArchiveWithURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    return [self serializeToURL:url error:error];
}

- (NVAirShaderResult *_Nullable)copyResultForKey:(const uint8_t[32])key {
    if (!key) {
        return nullptr;
    }
    std::vector<uint8_t> blob;
    {
        std::lock_guard<std::mutex> lock(_lock);
        auto it = _entries.find(keyToHexString(key));
        if (it == _entries.end()) {
            return nullptr;
        }
        blob = it->second.blob;
    }
    NVAirShaderResult *res = nullptr;
    if (nvair_result_deserialize(blob.data(), blob.size(), key, _nvDevice.hwInfo->sm, &res) != NVAIR_OK) {
        return nullptr;
    }
    return res;
}

- (NVAirShaderResult *_Nullable)copyResultForName:(NSString *)name maxThreads:(uint16_t *)maxThreads {
    if (!name || name.length == 0u) {
        return nullptr;
    }
    const std::string target = name.UTF8String;
    std::vector<uint8_t> blob;
    {
        std::lock_guard<std::mutex> lock(_lock);
        for (const auto &kv : _entries) {
            // A keyless lookup cannot validate legacy machine code against the original AIR.
            if (kv.second.supportsNamedLookup && (kv.second.name == target || kv.first == target)) {
                blob = kv.second.blob;
                *maxThreads = kv.second.maxThreads;
                break;
            }
        }
    }
    if (blob.empty()) {
        return nullptr;
    }
    NVAirShaderResult *res = nullptr;
    if (nvair_result_deserialize(blob.data(), blob.size(), nullptr, _nvDevice.hwInfo->sm, &res) != NVAIR_OK) {
        return nullptr;
    }
    return res;
}

@end

@implementation NVMTLPipelineLibrary {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    NSString *_filePath;
    BOOL _disableRunTimeCompilation;
    NVMTLBinaryArchive *_archive;
    NVMTLLibrary *_metallib;
    NSArray<NSString *> *_pipelineNames;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}
- (void)setLabel:(nullable NSString *)label {
    _label = [label copy];
}
- (BOOL)disableRunTimeCompilation {
    return _disableRunTimeCompilation;
}
- (void)setDisableRunTimeCompilation:(BOOL)disable {
    _disableRunTimeCompilation = disable;
}
- (NSArray<NSString *> *)pipelineNames {
    return _pipelineNames ? _pipelineNames : @[];
}
- (nullable NSArray<NSString *> *)metallibPaths {
    return _filePath ? @[ _filePath ] : @[];
}
- (nullable id)pipelineCache {
    return _archive;
}
- (nullable id)functionCache {
    return _metallib;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               filePath:(NSString *)filepath
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !filepath || filepath.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                         code:MTLLibraryErrorUnsupported
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid pipeline library path"}];
        }
        return nil;
    }

    NSData *fileData = [NSData dataWithContentsOfFile:filepath options:0 error:error];
    if (!fileData || fileData.length < 4u) {
        return nil;
    }

    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _filePath = [filepath copy];

    uint32_t magic = 0u;
    memcpy(&magic, fileData.bytes, sizeof(magic));
    if (magic == kNVBinaryArchiveMagic) {
        MTLBinaryArchiveDescriptor *bd = [[MTLBinaryArchiveDescriptor alloc] init];
        bd.url = [NSURL fileURLWithPath:filepath];
        _archive = [[NVMTLBinaryArchive alloc] initWithDevice:device descriptor:bd options:0u error:error];
        if (!_archive) {
            return nil;
        }
        _pipelineNames = [_archive archiveFunctionIds];
        return self;
    }

    if (memcmp(fileData.bytes, "MTLB", 4u) == 0) {
        _metallib = [[NVMTLLibrary alloc] initWithDevice:device metallibData:fileData error:error];
        if (!_metallib) {
            return nil;
        }
        _pipelineNames = _metallib.functionNames;
        return self;
    }

    if (error) {
        *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                     code:MTLLibraryErrorUnsupported
                                 userInfo:@{NSLocalizedDescriptionKey : @"Unrecognized pipeline library file format"}];
    }
    return nil;
}

- (nullable MTLComputePipelineDescriptor *)newComputePipelineDescriptorWithName:(NSString *)name
                                                                          error:(NSError *_Nullable *_Nullable)error {
    if (!name || !_metallib) {
        if (error) {
            *error =
                [NSError errorWithDomain:MTLLibraryErrorDomain
                                    code:MTLLibraryErrorFunctionNotFound
                                userInfo:@{NSLocalizedDescriptionKey : @"Compute pipeline descriptor unavailable"}];
        }
        return nil;
    }
    id<MTLFunction> fn = [_metallib newFunctionWithName:name];
    if (!fn) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLLibraryErrorDomain
                           code:MTLLibraryErrorFunctionNotFound
                       userInfo:@{
                           NSLocalizedDescriptionKey : [NSString stringWithFormat:@"Pipeline '%@' not found", name]
                       }];
        }
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.label = name;
    return desc;
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithName:(NSString *)name
                            options:(MTLPipelineOption)options
                         reflection:(MTLAutoreleasedComputePipelineReflection *_Nullable)reflection
                              error:(NSError *_Nullable *_Nullable)error {
    if (!name) {
        return nil;
    }
    if (_archive) {
        uint16_t maxThreads = 0u;
        NVAirShaderResult *res = [_archive copyResultForName:name maxThreads:&maxThreads];
        if (res && res->stage == NVAIR_STAGE_COMPUTE) {
            if (reflection) {
                *reflection = nil;
            }
            return static_cast<id<MTLComputePipelineState>>([[NVMTLComputePipelineState alloc] initWithDevice:_nvDevice
                                                                                            precompiledResult:res
                                                                                                      archive:_archive
                                                                                                   maxThreads:maxThreads
                                                                                                        label:name
                                                                                                        error:error]);
        }
        if (res) {
            nvair_result_destroy(res);
        }
    }
    if (_disableRunTimeCompilation) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLBinaryArchiveDomain
                           code:MTLBinaryArchiveErrorUnexpectedElement
                       userInfo:@{
                           NSLocalizedDescriptionKey : [NSString
                               stringWithFormat:@"Pipeline '%@' requires runtime compilation which is disabled", name]
                       }];
        }
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [self newComputePipelineDescriptorWithName:name error:error];
    if (!desc) {
        return nil;
    }
    return [_nvDevice newComputePipelineStateWithDescriptor:desc options:options reflection:reflection error:error];
}

- (nullable MTLRenderPipelineDescriptor *)newRenderPipelineDescriptorWithName:(NSString *)name
                                                                        error:(NSError *_Nullable *_Nullable)error {
    (void)name;
    if (error) {
        *error =
            [NSError errorWithDomain:MTLLibraryErrorDomain
                                code:MTLLibraryErrorFunctionNotFound
                            userInfo:@{NSLocalizedDescriptionKey : @"Render pipeline descriptor not found in library"}];
    }
    return nil;
}

- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithName:(NSString *)name
                           options:(MTLPipelineOption)options
                        reflection:(MTLAutoreleasedRenderPipelineReflection *_Nullable)reflection
                             error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    if (reflection) {
        *reflection = nil;
    }
    if (error) {
        *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                     code:MTLLibraryErrorFunctionNotFound
                                 userInfo:@{
                                     NSLocalizedDescriptionKey : [NSString
                                         stringWithFormat:@"Render pipeline '%@' not found", name ? name : @""]
                                 }];
    }
    return nil;
}

@end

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

@implementation NVMTLCompiler {
    __weak NVMTLDevice *_nvDevice;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device {
    self = [super init];
    if (self) {
        _nvDevice = device;
    }
    return self;
}

- (uint64_t)compilerFlags {
    return 0ull;
}
- (nullable NSString *)pluginPath {
    return nil;
}
- (BOOL)allowLibrariesFromOtherPlatforms {
    return YES;
}
- (void)unloadShaderCaches {
}
- (NSDictionary *)pipelineCacheStats {
    return @{};
}
- (NSDictionary *)libraryCacheStats {
    return @{};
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

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                      options:(MTLPipelineOption)options
                                   reflection:(MTLAutoreleasedComputePipelineReflection *_Nullable)reflection
                                        error:(NSError *_Nullable *_Nullable)error
                            completionHandler:
                                (MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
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
    }
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                                  reflection:(MTLAutoreleasedRenderPipelineReflection *_Nullable)reflection
                                       error:(NSError *_Nullable *_Nullable)error
                           completionHandler:
                               (MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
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
    }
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
    (void)options;
    (void)sync;
    (void)pipelineLibrary;
    (void)binaryArchives;
    (void)compilerTask;
    if (!completionHandler) {
        return;
    }
    dispatch_data_t data = embeddedReflection(function);
    // Only return generated AIRR to Metal.framework on macOS 14+ where _MTLFunctionInternal supports reflectionData.
    if (!data &&
        [function respondsToSelector:@selector(reflectionData)] &&
        [function respondsToSelector:@selector(bitcodeData)]) {
        data = reflectionFromBitcode([static_cast<id<NVMTLFunctionBitcodeSPI>>(function) bitcodeData],
                                     function.functionType);
    }
    if (data) {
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
