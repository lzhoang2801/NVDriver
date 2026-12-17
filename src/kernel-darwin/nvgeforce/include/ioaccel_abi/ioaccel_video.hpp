//
// ioaccel_video.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_ioaccel_video_hpp
#define nvgeforce_ioaccel_video_hpp

#include "ioaccel_family2.hpp"

namespace IOAccelVideoABI {
template <typename T> inline T &field(void *object, size_t offset) {
    return *reinterpret_cast<T *>(static_cast<uint8_t *>(object) + offset);
}

inline uint32_t eventBytes(IOAccelVideoContext2 *p) { return field<uint32_t>(p, 0x6d8); }
inline IOAccelEvent *eventSlots(IOAccelVideoContext2 *p) { return field<IOAccelEvent *>(p, 0x6a8); }
inline IOAccelEvent &contextEvent(IOAccelVideoContext2 *p) { return field<IOAccelEvent>(p, 0x5d0); }
inline uint16_t token(IOAccelCommandStreamInfo *p) { return field<uint16_t>(p, 0x20); }
inline uint16_t dwords(IOAccelCommandStreamInfo *p) { return field<uint16_t>(p, 0x22); }
inline uint32_t flags(IOAccelCommandStreamInfo *p) { return field<uint32_t>(p, 0x24); }
inline const void *payload(IOAccelCommandStreamInfo *p) { return field<const void *>(p, 0x28); }
inline uint8_t resourceType(IOAccelResource2 *p) { return field<uint8_t>(p, 0x14); }
inline IOAccelMemory *memory(IOAccelMemoryMap *p) { return field<IOAccelMemory *>(p, 0x18); }
inline IOAccelMemoryMap *mapping(IOAccelResource2 *p) { return field<IOAccelMemoryMap *>(p, 0x40); }
inline IOAccelTask *owner(IOAccelMemoryMap *p) { return field<IOAccelTask *>(p, 0x90); }
inline uint32_t planeOffset(IOAccelResource2 *p) { return field<uint32_t>(p, 0xfc); }
inline uint32_t planeIndex(IOAccelResource2 *p) { return field<uint32_t>(p, 0xf8); }
inline void *surfaceCache(IOAccelResource2 *p) { return field<void *>(p, 0xe0); }
inline const IOSurface *surface(void *p) { return field<const IOSurface *>(p, 0x10); }
}

#endif
