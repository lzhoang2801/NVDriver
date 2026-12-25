//
// NVVideoRegistry.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoregistry_hpp
#define nvgeforce_nvvideoregistry_hpp

#include <IOKit/IORegistryEntry.h>
#include <IOKit/IOService.h>
#include <stdint.h>

void nvVideoPublishDecodeProperties(IORegistryEntry *node, uint32_t arch, uint32_t decodeClass);
void nvVideoPublishEncodeProperties(IORegistryEntry *node, uint32_t arch, uint32_t encodeClass);
IOService *nvAppleAvdPublish(IOService *provider, uint32_t arch, uint32_t decodeClass);
void nvAppleAvdTeardown(IOService *&service);

#endif
