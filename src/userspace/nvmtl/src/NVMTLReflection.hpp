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

NSArray<MTLArgument *> *buildArgumentsFromAirReflection(const NVAirReflection *refl) NS_RETURNS_RETAINED;
#pragma clang diagnostic pop

MTLComputePipelineReflection *computeReflectionFromAir(const NVAirShaderResult &result) NS_RETURNS_RETAINED;
MTLComputePipelineReflection *openCLReflection(id<MTLFunction> function,
                                               const NVAirShaderResult &result) NS_RETURNS_RETAINED;
NSData *extractNSDataFromBitcodeObj(id obj);
dispatch_data_t embeddedReflection(id<MTLFunction> function);
dispatch_data_t reflectionFromBitcode(id bitcode, MTLFunctionType stage);
dispatch_data_t stitchingReflectionFromBitcode(id bitcode, NSString *name);
