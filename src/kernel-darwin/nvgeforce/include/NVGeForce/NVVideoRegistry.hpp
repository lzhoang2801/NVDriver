//
// NVVideoRegistry.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideoregistry_hpp
#define nvgeforce_nvvideoregistry_hpp

#include <IOKit/IORegistryEntry.h>
#include <stdint.h>

void nvVideoPublishDecodeProperties(IORegistryEntry *node, uint32_t arch, uint32_t decodeClass);
void nvVideoPublishEncodeProperties(IORegistryEntry *node, uint32_t arch, uint32_t encodeClass);
bool nvVideoPublishAV1Properties(IORegistryEntry *node);

#endif
