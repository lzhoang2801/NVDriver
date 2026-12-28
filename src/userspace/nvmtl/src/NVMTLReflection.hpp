//
// NVMTLReflection.hpp
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#pragma once
#import "nvmtl_internal.hpp"

@protocol NVMTLFunctionBitcodeSPI <NSObject>
@optional
- (nullable id)bitcodeData;
- (nullable id)precompiledOutput;
- (void)setPrecompiledOutput:(dispatch_data_t)data;
- (nullable id)reflectionData;
- (nullable id)functionConstantValues;
@end

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
@interface NVMTLRenderPipelineReflectionImpl : MTLRenderPipelineReflection
- (instancetype)initWithVertexArguments:(nullable NSArray<MTLArgument *> *)vertexArgs
                      fragmentArguments:(nullable NSArray<MTLArgument *> *)fragmentArgs
                        objectArguments:(nullable NSArray<MTLArgument *> *)objectArgs
                          meshArguments:(nullable NSArray<MTLArgument *> *)meshArgs
                             usageFlags:(uint64_t)usageFlags;
@end

NSArray<MTLArgument *> *buildArgumentsFromAirReflection(NVMTLDevice *device,
                                                        const NVAirReflection *refl) NS_RETURNS_RETAINED;
#pragma clang diagnostic pop

MTLComputePipelineReflection *computeReflectionFromAir(NVMTLDevice *device,
                                                       const NVAirShaderResult &result) NS_RETURNS_RETAINED;
MTLComputePipelineReflection *openCLReflection(NVMTLDevice *device,
                                               id<MTLFunction> function,
                                               const NVAirShaderResult &result) NS_RETURNS_RETAINED;
NSData *extractNSDataFromBitcodeObj(id obj);
NSData *extractLibraryContainerData(id<MTLLibrary> library);
dispatch_data_t functionReflectionData(id<MTLFunction> function, NSUInteger options, NSString **error);
