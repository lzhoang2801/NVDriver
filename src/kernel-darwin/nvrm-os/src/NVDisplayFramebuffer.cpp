//
// NVDisplayFramebuffer.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <kern/thread.h>
#include <IOKit/IOLib.h>
#include <IOKit/IODeviceMemory.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>
#include <IOKit/graphics/IODisplay.h>
#include <IOKit/ndrvsupport/IOMacOSVideo.h>
#include <IOKit/pwr_mgt/IOPM.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSData.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <pexpert/pexpert.h>
#include <class/clc570.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"
#include "NVRMOpen/NVAGDC.hpp"

OSDefineMetaClassAndStructors(NVDADisplayFramebuffer, super);
OSDefineMetaClassAndStructors(NVDisplayFramebufferAMD, NVDADisplayFramebuffer);

static constexpr const char kNVPixelFormats[] = IO32BitDirectPixels "\0" kIO30BitDirectPixels "\0"
                                                                    "-16FR16FG16FB16\0";

// macOS SDK IOGRAPHICSTYPES_REV 72..76 & IOGraphicsFamily constants absent from MacKernelSDK (REV 71).
static constexpr uint32_t kNVRangeSupportsVRR = 0x00000010U;
static constexpr uint16_t kNVDynamicRangeTraditionalGammaSDR = 0x0020U;
static constexpr uint16_t kNVRangeDynamicRangeTraditionalGammaSDR = 0x0020U;
static constexpr uint32_t kNVFBSetTransformOption = 0x00000400U; // kIOFBSetTransform in IOFBProbeOptions
static constexpr uint32_t kNVMaxVrrVerticalBlanking = 16384U;

static inline bool isDynamicRangeHdr(uint16_t dynRange) {
    return (dynRange == kIODynamicRangeHDR10) || (dynRange == kIODynamicRangeTraditionalGammaHDR);
}

static inline uint32_t maskToColorBpc(uint16_t mask) {
    if (mask & kIOBitsPerColorComponent12) {
        return 12U;
    }
    if (mask & kIOBitsPerColorComponent10) {
        return 10U;
    }
    if (mask & kIOBitsPerColorComponent8) {
        return 8U;
    }
    if (mask & kIOBitsPerColorComponent6) {
        return 6U;
    }
    return 0U;
}

static inline uint32_t encodingToNvkmsColorFormat(uint16_t encoding) {
    switch (encoding) {
    case kIOPixelEncodingRGB444:
        return NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_RGB;
    case kIOPixelEncodingYCbCr444:
        return NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr444;
    case kIOPixelEncodingYCbCr422:
        return NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr422;
    case kIOPixelEncodingYCbCr420:
    default:
        return NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    }
}

static inline uint32_t bpcToNvkmsColorBpc(uint32_t bpc) {
    switch (bpc) {
    case 6U:
        return NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_6;
    case 8U:
        return NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_8;
    case 10U:
        return NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_10;
    case 12U:
        return NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_12;
    default:
        return NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
    }
}

static inline uint16_t ceaLuminanceCodeToNits(uint8_t cv) {
    if (cv == 0U) {
        return 0U;
    }
    // CTA-861-G: L = 50 * 2^(CV / 32). Integer approximation via 32-step 2^(k/32) LUT (Q12).
    static constexpr uint16_t kPow2FracQ12[32] {
        4096, 4186, 4277, 4371, 4467, 4565, 4665, 4767, 4871, 4978, 5087, 5198, 5312, 5429, 5548, 5669,
        5793, 5920, 6049, 6182, 6317, 6455, 6597, 6741, 6889, 7040, 7194, 7351, 7512, 7677, 7845, 8017,
    };
    const uint32_t whole = static_cast<uint32_t>(cv) >> 5;
    const uint32_t frac = static_cast<uint32_t>(cv) & 31U;
    const uint64_t val =
        (whole < 16U) ? (((50ULL * static_cast<uint64_t>(kPow2FracQ12[frac])) << whole) >> 12) : 10000ULL;
    return (val > 10000ULL) ? 10000U : static_cast<uint16_t>(val);
}

static void parseEdidVrrAndHdrCaps(const uint8_t *edid,
                                   uint32_t edidLen,
                                   bool isDp,
                                   bool nvkmsVrrSupported,
                                   uint32_t *outVrrMinHz,
                                   uint32_t *outVrrMaxHz,
                                   bool *outEdidHdrSupported,
                                   bool *outHasHdrMeta,
                                   struct NvKmsHDRStaticMetadata *outHdrMeta) {
    if (outVrrMinHz) {
        *outVrrMinHz = 0U;
    }
    if (outVrrMaxHz) {
        *outVrrMaxHz = 0U;
    }
    if (outEdidHdrSupported) {
        *outEdidHdrSupported = false;
    }
    if (outHasHdrMeta) {
        *outHasHdrMeta = false;
    }
    if (outHdrMeta) {
        memset(outHdrMeta, 0, sizeof(*outHdrMeta));
    }
    if (edid == nullptr || edidLen < 128U) {
        return;
    }
    static constexpr uint8_t kEdidHeader[8] {0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00};
    if (memcmp(edid, kEdidHeader, sizeof(kEdidHeader)) != 0) {
        return;
    }

    uint32_t rangeMinHz = 0U;
    uint32_t rangeMaxHz = 0U;
    uint32_t hfMinHz = 0U;
    uint32_t hfMaxHz = 0U;
    uint32_t fsMinHz = 0U;
    uint32_t fsMaxHz = 0U;
    uint32_t didMinHz = 0U;
    uint32_t didMaxHz = 0U;

    // EDID 1.4 base block Display Descriptors (0xFD = Monitor Range Limits).
    for (uint32_t off = 54U; off + 18U <= 126U; off += 18U) {
        const uint8_t *d = edid + off;
        if (d[0] == 0U && d[1] == 0U && d[2] == 0U && d[3] == 0xFDU) {
            const uint8_t flags = d[4];
            const uint32_t minV = static_cast<uint32_t>(d[5]) + ((flags & 0x01U) ? 255U : 0U);
            const uint32_t maxV = static_cast<uint32_t>(d[6]) + ((flags & 0x02U) ? 255U : 0U);
            if (minV >= 20U && maxV > minV && maxV <= 1000U) {
                rangeMinHz = minV;
                rangeMaxHz = maxV;
            }
        }
    }

    // Parse CTA-861 and DisplayID extension blocks.
    const uint32_t numBlocks = edidLen / 128U;
    for (uint32_t blk = 1U; blk < numBlocks; ++blk) {
        const uint8_t *b = edid + (blk * 128U);
        if (b[0] == 0x02U) {
            // CTA-861 extension block.
            const uint32_t dtdStart = (b[2] <= 127U) ? static_cast<uint32_t>(b[2]) : 127U;
            uint32_t pos = 4U;
            while (pos < dtdStart) {
                const uint8_t hdr = b[pos];
                const uint8_t tag = (hdr >> 5) & 0x07U;
                const uint32_t len = hdr & 0x1FU;
                if (pos + 1U + len > dtdStart) {
                    break;
                }
                const uint8_t *p = b + pos + 1U;
                if (tag == 3U && len >= 3U) {
                    const uint32_t oui = (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[1]) << 8) |
                                         static_cast<uint32_t>(p[0]);
                    if (oui == 0xC45DD8U && len >= 10U) {
                        // HDMI Forum VSDB (HDMI 2.1 VRR).
                        const uint32_t vMin = p[8] & 0x3FU;
                        const uint32_t vMax = ((static_cast<uint32_t>(p[8] >> 6) & 0x03U) << 8) | p[9];
                        if (vMin >= 20U && vMin <= 63U) {
                            hfMinHz = vMin;
                            if (vMax > vMin && vMax <= 1000U) {
                                hfMaxHz = vMax;
                            }
                        }
                    } else if (oui == 0x00001AU && len >= 7U) {
                        // AMD FreeSync VSDB (used by many DP Adaptive-Sync monitors to report exact min/max Hz).
                        const uint32_t vMin = p[5];
                        const uint32_t vMax = p[6];
                        if (vMin >= 20U && vMax > vMin && vMax <= 1000U) {
                            fsMinHz = vMin;
                            fsMaxHz = vMax;
                        }
                    }
                } else if (tag == 7U && len >= 2U && p[0] == 0x06U) {
                    // CTA-861 HDR Static Metadata Data Block.
                    const uint8_t eotfMask = p[1];
                    const bool supportsPq = (eotfMask & 0x04U) != 0U;
                    const bool supportsTradHdr = (eotfMask & 0x02U) != 0U;
                    if (supportsPq || supportsTradHdr) {
                        if (outEdidHdrSupported) {
                            *outEdidHdrSupported = true;
                        }
                        if (outHdrMeta) {
                            // Standard BT.2020 primaries + D65 white point (0.00002 units) as fallback defaults.
                            outHdrMeta->displayPrimaries[0].x = 35400U;
                            outHdrMeta->displayPrimaries[0].y = 14600U;
                            outHdrMeta->displayPrimaries[1].x = 8500U;
                            outHdrMeta->displayPrimaries[1].y = 39850U;
                            outHdrMeta->displayPrimaries[2].x = 6550U;
                            outHdrMeta->displayPrimaries[2].y = 2300U;
                            outHdrMeta->whitePoint.x = 15635U;
                            outHdrMeta->whitePoint.y = 16450U;
                            const uint16_t maxLum = (len >= 4U) ? ceaLuminanceCodeToNits(p[3]) : 0U;
                            const uint16_t avgLum = (len >= 5U) ? ceaLuminanceCodeToNits(p[4]) : 0U;
                            outHdrMeta->maxDisplayMasteringLuminance = (maxLum > 0U) ? maxLum : 1000U;
                            outHdrMeta->minDisplayMasteringLuminance = 50U; // 0.005 nit (0.0001 nit units)
                            outHdrMeta->maxCLL = (maxLum > 0U) ? maxLum : 1000U;
                            outHdrMeta->maxFALL = (avgLum > 0U) ? avgLum : 400U;
                            if (outHasHdrMeta) {
                                *outHasHdrMeta = true;
                            }
                        }
                    }
                }
                pos += 1U + len;
            }
        } else if (b[0] == 0x70U) {
            // DisplayID extension block: byte 2 = payload length.
            const uint32_t payloadEnd = (static_cast<uint32_t>(b[2]) + 5U <= 127U) ? (static_cast<uint32_t>(b[2]) + 5U)
                                                                                   : 127U;
            uint32_t pos = 5U;
            while (pos + 3U <= payloadEnd) {
                const uint8_t dTag = b[pos];
                const uint32_t dLen = b[pos + 2U];
                if (pos + 3U + dLen > payloadEnd) {
                    break;
                }
                const uint8_t *dp = b + pos + 3U;
                if (dTag == 0x09U && dLen >= 15U) {
                    // DisplayID 1.3 Video Timing Range Limits (tag 0x09).
                    const uint32_t vMin = dp[10];
                    const uint32_t vMax = dp[11];
                    if (vMin >= 20U && vMax > vMin && vMax <= 1000U) {
                        didMinHz = vMin;
                        didMaxHz = vMax;
                    }
                } else if (dTag == 0x25U && dLen >= 9U) {
                    // DisplayID 2.0 Dynamic Video Timing Range Limits (tag 0x25; 10-bit max rate).
                    const uint32_t vMin = dp[6];
                    const uint32_t vMax = (static_cast<uint32_t>(dp[8] & 0x03U) << 8) | dp[7];
                    if (vMin >= 20U && vMax > vMin && vMax <= 1000U) {
                        didMinHz = vMin;
                        didMaxHz = vMax;
                    }
                }
                pos += 3U + dLen;
            }
        }
    }

    if (nvkmsVrrSupported) {
        uint32_t vMin = 0U;
        uint32_t vMax = 0U;
        if (!isDp && hfMinHz > 0U) {
            // HDMI 2.1 Forum VRR.
            vMin = hfMinHz;
            vMax = (hfMaxHz > vMin) ? hfMaxHz : rangeMaxHz;
        } else if (isDp) {
            // DP Adaptive-Sync / G-Sync: prefer explicit FreeSync/DisplayID bounds, else EDID range limits.
            if (fsMinHz > 0U) {
                vMin = fsMinHz;
                vMax = fsMaxHz;
            } else if (didMinHz > 0U) {
                vMin = didMinHz;
                vMax = didMaxHz;
            } else if (rangeMinHz > 0U) {
                vMin = rangeMinHz;
                vMax = rangeMaxHz;
            }
        } else if (rangeMinHz > 0U) {
            vMin = rangeMinHz;
            vMax = rangeMaxHz;
        }
        if (outVrrMinHz) {
            *outVrrMinHz = vMin;
        }
        if (outVrrMaxHz) {
            *outVrrMaxHz = vMax;
        }
    }
}

static IOPMPowerState kNVFBPowerStates[3] {
    {kIOPMPowerStateVersion1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {kIOPMPowerStateVersion1, 0, 0, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0},
    {kIOPMPowerStateVersion1, kIOPMDeviceUsable, kIOPMPowerOn, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0},
};

static inline uint32_t alignPitch256(uint32_t width, uint32_t bytesPerPixel) {
    return ((width * bytesPerPixel) + 255U) & ~255U;
}

static inline NvS16 clampToS16(int32_t v) {
    if (v < -32768) {
        return -32768;
    }
    if (v > 32767) {
        return 32767;
    }
    return static_cast<NvS16>(v);
}

static inline uint16_t colorBpcToMask(uint32_t bpc) {
    if (bpc == 6U) {
        return static_cast<uint16_t>(kIOBitsPerColorComponent6);
    }
    if (bpc >= 12U) {
        return static_cast<uint16_t>(kIOBitsPerColorComponent12);
    }
    if (bpc >= 10U) {
        return static_cast<uint16_t>(kIOBitsPerColorComponent10);
    }
    return static_cast<uint16_t>(kIOBitsPerColorComponent8);
}

static uintptr_t connectionDepthMask(uint16_t encoding, uint32_t bpc) {
    const unsigned shift = encoding == kIOPixelEncodingYCbCr422 ? 16U : encoding == kIOPixelEncodingYCbCr444 ? 8U : 0U;
    return static_cast<uintptr_t>(colorBpcToMask(bpc)) << shift;
}

static void writeIdentityCscMatrix(struct NvKmsCscMatrix *out) {
    memset(out, 0, sizeof(*out));
    out->m[0][0] = 0x10000;
    out->m[1][1] = 0x10000;
    out->m[2][2] = 0x10000;
}

static void writeSwapRbCscMatrix(struct NvKmsCscMatrix *out) {
    memset(out, 0, sizeof(*out));
    out->m[0][2] = 0x10000;
    out->m[1][1] = 0x10000;
    out->m[2][0] = 0x10000;
}

static __attribute__((noinline)) void initHeadLayerCscDefaults(struct NvKmsKapiHeadRequestedConfig &hc,
                                                               const NVRMHeadDisplayState *preserveHead) {
    for (uint32_t l = 0U; l < NVKMS_KAPI_LAYER_MAX; ++l) {
        if (preserveHead != nullptr && l < NVRM_DISPLAY_MAX_FLIP_LAYERS && preserveHead->layerCscActive[l]) {
            hc.layerRequestedConfig[l].config.csc = preserveHead->layerCscMatrix[l];
        } else {
            writeIdentityCscMatrix(&hc.layerRequestedConfig[l].config.csc);
        }
        hc.layerRequestedConfig[l].config.cscUseMain = NV_FALSE;
    }
}

struct NVScanoutBacking {
    NVScanoutBacking *next;
    IODeviceMemory *range;
    struct NvKmsKapiMemory *memory;
    void *cpu;
    NVRMMemoryHandle *offline;
};

static IODeviceMemory *makeScanoutRange(NVRMOpenAdapter *adapter,
                                        uint64_t base,
                                        uint64_t bytes,
                                        struct NvKmsKapiMemory *mem,
                                        void *cpu,
                                        NVRMMemoryHandle *offline) {
    auto *entry = static_cast<NVScanoutBacking *>(IOMallocZero(sizeof(NVScanoutBacking)));
    if (!entry) {
        return nullptr;
    }
    auto *range = IODeviceMemory::withRange(base, bytes);
    if (!range) {
        IOFree(entry, sizeof(*entry));
        return nullptr;
    }
    entry->range = range;
    entry->memory = mem;
    entry->cpu = cpu;
    entry->offline = offline;
    range->retain();
    NVScopedLock guard(NVRMOpenRegistry::getKernelMapLock());
    entry->next = adapter->scanoutBackings;
    adapter->scanoutBackings = entry;
    return range;
}

void NVRMOpenRegistry::drainScanoutBackings(NVRMOpenAdapter *adapter, struct NvKmsKapiDevice *dev, bool stopped) {
    NVScanoutBacking *drop = nullptr;
    {
        NVScopedLock guard(getKernelMapLock());
        for (auto **link = &adapter->scanoutBackings; *link;) {
            auto *entry = *link;
            // The list owns a reference. A published head, an in-flight caller or any map owns another.
            if ((!entry->offline && !dev) || (!stopped && entry->range->getRetainCount() != 1)) {
                link = &entry->next;
                continue;
            }
            *link = entry->next;
            entry->next = drop;
            drop = entry;
        }
    }
    while (drop) {
        auto *next = drop->next;
        if (stopped && drop->range->getRetainCount() != 1) {
            // IOFramebuffer has stopped and dropped its own kernel map. Revoke surviving client mappings.
            drop->range->redirect(kernel_task, true);
        }
        drop->range->release();
        if (drop->offline) {
            rmMemoryRelease(adapter, drop->offline);
        } else {
            const auto &kapi = adapter->nvkmsKapiTable;
            kapi.unmapMemory(dev, drop->memory, NVKMS_KAPI_MAPPING_TYPE_KERNEL, drop->cpu);
            kapi.freeMemory(dev, drop->memory);
        }
        IOFree(drop, sizeof(*drop));
        drop = next;
    }
}

static bool scanoutRangeFits(uint64_t bar, uint64_t capacity, uint64_t base, uint64_t mapped, uint64_t bytes) {
    return bar &&
           base >= bar &&
           !(base & PAGE_MASK) &&
           bytes &&
           bytes <= mapped &&
           bytes <= capacity &&
           base - bar <= capacity - bytes &&
           bytes - 1ULL <= UINT64_MAX - base;
}

static __attribute__((noinline)) IOReturn allocAndMapScanoutSurface(NVRMOpenAdapter *adapter,
                                                                    struct NvKmsKapiDevice *dev,
                                                                    uint32_t width,
                                                                    uint32_t height,
                                                                    IOIndex depth,
                                                                    IODeviceMemory **outRange,
                                                                    struct NvKmsKapiSurface **outSurf) {
    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    const uint32_t bytesPerPixel = (depth == 2) ? 8U : 4U;
    if (width == 0U || height == 0U || width > UINT16_MAX || height > UINT16_MAX) {
        return kIOReturnBadArgument;
    }
    const uint32_t pitch = alignPitch256(width, bytesPerPixel);
    if ((pitch >> 6) > 8191U) {
        return kIOReturnUnsupported;
    }
    const enum NvKmsSurfaceMemoryFormat format =
        (depth == 2) ? NvKmsSurfaceMemoryFormatRF16GF16BF16AF16
                     : ((depth == 1) ? NvKmsSurfaceMemoryFormatA2B10G10R10 : NvKmsSurfaceMemoryFormatA8R8G8B8);
    const uint64_t surfSize = static_cast<uint64_t>(pitch) * static_cast<uint64_t>(height);
    NvU8 compressible = 0;
    struct NvKmsKapiAllocateMemoryParams memParams {};
    memParams.layout = NvKmsSurfaceMemoryLayoutPitch;
    memParams.type = NVKMS_KAPI_ALLOCATION_TYPE_SCANOUT;
    memParams.size = (surfSize + 4095ULL) & ~4095ULL;
    memParams.noDisplayCaching = NV_FALSE;
    memParams.useVideoMemory = NV_TRUE;
    memParams.compressible = &compressible;

    struct NvKmsKapiMemory *newMem = kapi.allocateMemory(dev, &memParams);
    if (newMem == nullptr) {
        return kIOReturnNoMemory;
    }

    struct NvKmsKapiCreateSurfaceParams surfParams {};
    surfParams.planes[0].memory = newMem;
    surfParams.planes[0].offset = 0;
    surfParams.planes[0].pitch = pitch;
    surfParams.width = width;
    surfParams.height = height;
    surfParams.format = format;
    surfParams.explicit_layout = NV_TRUE;
    surfParams.layout = NvKmsSurfaceMemoryLayoutPitch;

    struct NvKmsKapiSurface *newSurf = kapi.createSurface(dev, &surfParams);
    if (newSurf == nullptr) {
        if (kapi.freeMemory != nullptr) {
            kapi.freeMemory(dev, newMem);
        }
        return kIOReturnNoResources;
    }

    void *cpu = nullptr;
    uint64_t base = 0;
    uint64_t length = 0;
    IODeviceMemory *range = nullptr;
    if (kapi.mapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, &cpu) &&
        cpu &&
        NVRMOpenRegistry::lookupKernelMappingPhys(cpu, &base, &length, true) &&
        scanoutRangeFits(adapter->info.bar1PhysAddr, adapter->info.bar1Length, base, length, memParams.size)) {
        range = makeScanoutRange(adapter, base, surfSize, newMem, cpu, nullptr);
    }
    if (!range) {
        kapi.destroySurface(dev, newSurf);
        if (cpu) {
            kapi.unmapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, cpu);
        }
        kapi.freeMemory(dev, newMem);
        return kIOReturnNoResources;
    }
    memset(cpu, 0, static_cast<size_t>(memParams.size));
    __asm__ volatile("sfence" ::: "memory");
    *outRange = range;
    *outSurf = newSurf;
    return kIOReturnSuccess;
}

class NVNvkmsDeviceRef {
public:
    explicit NVNvkmsDeviceRef(NVRMOpenAdapter *adapter) : _adapter(adapter), _dev(nullptr) {
        if (_adapter != nullptr) {
            _dev = NVRMOpenRegistry::retainNvkmsDevice(_adapter);
        }
    }

    ~NVNvkmsDeviceRef() { release(); }

    void release() {
        if (_dev != nullptr && _adapter != nullptr) {
            _dev = nullptr;
            NVRMOpenRegistry::releaseNvkmsDevice(_adapter);
        }
    }

    struct NvKmsKapiDevice *get() const { return _dev; }
    struct NvKmsKapiDevice *detach() {
        auto *dev = _dev;
        _dev = nullptr;
        return dev;
    }

    NVNvkmsDeviceRef(const NVNvkmsDeviceRef &) = delete;
    NVNvkmsDeviceRef &operator=(const NVNvkmsDeviceRef &) = delete;

private:
    NVRMOpenAdapter *_adapter;
    struct NvKmsKapiDevice *_dev;
};

static constexpr uint32_t kPanelMax = 1024U;
static constexpr uint32_t kLinearMax = 65535U;
static constexpr uint32_t kUsableMin = kLinearMax / 100U;
static constexpr uint64_t kPanelMaxSquared = static_cast<uint64_t>(kPanelMax) * kPanelMax;

// Only the optical scale uses gamma. NVKMS takes the calibrated perceptual percentage directly.
static uint32_t panelToLinear(uint32_t level) {
    if (!level) {
        return 0;
    }
    if (level >= kPanelMax) {
        return kLinearMax;
    }
    const uint64_t scaled = static_cast<uint64_t>(level) * level * kLinearMax;
    const uint32_t linear = static_cast<uint32_t>((scaled + kPanelMaxSquared / 2U) / kPanelMaxSquared);
    return linear ? linear : 1U;
}

static uint32_t linearToPanel(uint32_t linear) {
    if (!linear) {
        return 0;
    }
    if (linear >= kLinearMax) {
        return kPanelMax;
    }
    const uint64_t squared = (linear * kPanelMaxSquared + kLinearMax / 2U) / kLinearMax;
    uint32_t low = 1;
    uint32_t high = kPanelMax;
    // For integer n, sqrt(n) rounds above m exactly when n exceeds m * (m + 1).
    while (low < high) {
        const uint32_t mid = (low + high) / 2U;
        if (squared > mid * (mid + 1U)) {
            low = mid + 1U;
        } else {
            high = mid;
        }
    }
    return low;
}

static bool setPanelParameters(OSDictionary *params, uint32_t level, uint32_t linear, bool probe) {
    if (probe) {
        return IODisplay::setParameter(params, gIODisplayBrightnessProbeKey, level) &&
               IODisplay::setParameter(params, gIODisplayLinearBrightnessProbeKey, linear);
    }
    return IODisplay::setParameter(params, gIODisplayBrightnessKey, level) &&
           IODisplay::setParameter(params, gIODisplayLinearBrightnessKey, linear) &&
           IODisplay::setParameter(
               params, gIODisplayUsableLinearBrightnessKey, linear < kUsableMin ? kUsableMin : linear);
}

class NVPanelParameters : public IODisplayParameterHandler {
    OSDeclareDefaultStructors(NVPanelParameters);
    OSDictionary *_parameters = nullptr;

public:
    void free() override {
        OSSafeReleaseNULL(_parameters);
        IODisplayParameterHandler::free();
    }
    bool setDisplay(IODisplay *display) override;
    bool doIntegerSet(OSDictionary *, const OSSymbol *key, UInt32 value) override;
    bool doDataSet(const OSSymbol *, OSData *) override { return false; }
    bool doUpdate() override { return true; }
};

OSDefineMetaClassAndStructors(NVPanelParameters, IODisplayParameterHandler);

bool NVPanelParameters::setDisplay(IODisplay *display) {
    auto *connection = display ? display->getConnection() : nullptr;
    auto *fb = connection ? OSDynamicCast(NVDADisplayFramebuffer, connection->getFramebuffer()) : nullptr;
    if (!fb || fb != getProvider() || connection->getConnection() != 0) {
        return false;
    }
    uint32_t level;
    uint32_t power;
    {
        NVScopedLock guard(fb->_fbLock);
        if (!fb->_hasBacklight || fb->_panelHandler != this) {
            return false;
        }
        level = fb->_brightness;
        power = fb->_panelPower;
    }

    OSObject *old = display->copyProperty(gIODisplayParametersKey);
    auto *existing = OSDynamicCast(OSDictionary, old);
    auto *merged = existing ? OSDictionary::withDictionary(existing) : OSDictionary::withCapacity(8);
    OSSafeReleaseNULL(old);
    auto *params = OSDictionary::withCapacity(7);
    if (!merged || !params) {
        OSSafeReleaseNULL(merged);
        OSSafeReleaseNULL(params);
        return false;
    }
    const uint32_t linear = panelToLinear(level);
    const bool ok =
        IODisplay::addParameter(params, gIODisplayBrightnessKey, 0, kPanelMax) &&
        IODisplay::addParameter(params, gIODisplayLinearBrightnessKey, 0, kLinearMax) &&
        IODisplay::addParameter(params, gIODisplayUsableLinearBrightnessKey, kUsableMin, kLinearMax) &&
        IODisplay::addParameter(params, gIODisplayBrightnessProbeKey, 0, kPanelMax) &&
        IODisplay::addParameter(params, gIODisplayLinearBrightnessProbeKey, 0, kLinearMax) &&
        setPanelParameters(params, level, linear, false) &&
        setPanelParameters(params, level, linear, true) &&
        IODisplay::addParameter(params, gIODisplayPowerStateKey, kIODisplayPowerStateOff, kIODisplayPowerStateOn) &&
        IODisplay::setParameter(params, gIODisplayPowerStateKey, power) &&
        IODisplay::addParameter(params, gIODisplayParametersCommitKey, 0, 0) &&
        merged->merge(params) &&
        display->setProperty(gIODisplayParametersKey, merged);
    merged->release();
    if (ok) {
        NVScopedLock guard(fb->_fbLock);
        OSSafeReleaseNULL(_parameters);
        _parameters = params;
    } else {
        params->release();
    }
    return ok;
}

bool NVPanelParameters::doIntegerSet(OSDictionary *params, const OSSymbol *key, UInt32 value) {
    if (!key || !params) {
        return false;
    }
    IORegistryEntry *parent = copyParentEntry(gIOServicePlane);
    auto *fb = OSDynamicCast(NVDADisplayFramebuffer, parent);
    bool ok = false;
    if (fb) {
        NVScopedLock guard(fb->_fbLock);
        // A platform calibration handler can replace a parameter with a different range.
        auto *entry = _parameters ? _parameters->getObject(key) : nullptr;
        if (fb->_hasBacklight &&
            fb->_panelHandler == this &&
            entry &&
            (entry == params || entry == params->getObject(key))) {
            if (key == gIODisplayParametersCommitKey) {
                ok = true;
            } else if (key == gIODisplayPowerStateKey) {
                ok = fb->setPanelLevelLocked(fb->_brightness, value) == kIOReturnSuccess &&
                     IODisplay::setParameter(_parameters, key, value);
            } else if (key == gIODisplayUsableLinearBrightnessKey) {
                // Modeset replay includes this derived range even when the requested level is zero.
                SInt32 current = 0;
                ok = IODisplay::getIntegerRange(_parameters, key, &current, nullptr, nullptr) &&
                     value == static_cast<uint32_t>(current);
            } else {
                const bool probe = key == gIODisplayBrightnessProbeKey || key == gIODisplayLinearBrightnessProbeKey;
                const bool isLinear = key == gIODisplayLinearBrightnessKey || key == gIODisplayLinearBrightnessProbeKey;
                const uint32_t max = isLinear ? kLinearMax : kPanelMax;
                const uint32_t clamped = value > max ? max : value;
                // Either scale can lose precision on a round trip. Preserve both values during modeset replay.
                SInt32 current = 0;
                const bool replay = !probe &&
                                    IODisplay::getIntegerRange(_parameters, key, &current, nullptr, nullptr) &&
                                    clamped == static_cast<uint32_t>(current);
                if (replay) {
                    ok = fb->setPanelLevelLocked(fb->_brightness, fb->_panelPower) == kIOReturnSuccess;
                } else {
                    const uint32_t level = isLinear ? linearToPanel(clamped) : clamped;
                    const uint32_t linear = isLinear ? clamped : panelToLinear(clamped);
                    ok = (probe || fb->setPanelLevelLocked(level, fb->_panelPower) == kIOReturnSuccess) &&
                         setPanelParameters(_parameters, level, linear, probe);
                }
            }
        }
    }
    OSSafeReleaseNULL(parent);
    return ok;
}

void NVDADisplayFramebuffer::updatePanelHandler(NVPanelParameters *retired) {
    if (retired) {
        retired->terminate(kIOServiceRequired);
        retired->release();
    }
    NVScopedLock guard(_fbLock);
    if (_hasBacklight == (_panelHandler != nullptr)) {
        return;
    }
    NVPanelParameters *old = _panelHandler;
    _panelHandler = nullptr;
    guard.unlock();
    if (old) {
        old->terminate(kIOServiceRequired);
        old->release();
        return;
    }
    auto *handler = OSTypeAlloc(NVPanelParameters);
    if (!handler) {
        return;
    }
    if (!handler->init() || !handler->attach(this)) {
        handler->release();
        return;
    }
    if (!handler->start(this)) {
        handler->detach(this);
        handler->release();
        return;
    }
    // IOGraphics checks for a backlight service once on first open. Never displace an existing platform provider.
    if (auto *match = nameMatching("backlight")) {
        IOService *service = copyMatchingService(match);
        match->release();
        if (!service) {
            handler->setName("backlight");
        }
        OSSafeReleaseNULL(service);
    }
    guard.lock();
    if (!_hasBacklight || _panelHandler) {
        guard.unlock();
        handler->stop(this);
        handler->detach(this);
        handler->release();
        return;
    }
    _panelHandler = handler;
    handler->retain();
    guard.unlock();
    handler->registerService(kIOServiceSynchronous);
    handler->release();
}

static uint32_t panelPercent(uint32_t level, uint32_t power) {
    if (!level || power == kIODisplayPowerStateOff) {
        return 0;
    }
    const uint32_t percent = (level * 100U + kPanelMax / 2U) / kPanelMax;
    return power == kIODisplayPowerStateMinUsable || !percent ? 1U : percent;
}

IOReturn NVDADisplayFramebuffer::setPanelLevelLocked(uint32_t brightness, uint32_t power) {
    if (!_hasBacklight) {
        return kIOReturnUnsupported;
    }
    if (power > kIODisplayPowerStateOn) {
        return kIOReturnBadArgument;
    }
    const uint32_t level = brightness > kPanelMax ? kPanelMax : brightness;
    const uint32_t percent = panelPercent(level, power);
    if (_restorePending || percent != panelPercent(_brightness, _panelPower)) {
        if (_dpmsOff ||
            _powerState < 2 ||
            _currentModeId == kOfflineModeId ||
            __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            _restorePending = true;
        } else {
            NVNvkmsDeviceRef dev(_adapter);
            if (!dev.get() ||
                !NVRMOpenRegistry::nvkmsSetBacklight(_adapter, _displayHandle, percent, _restorePending)) {
                return kIOReturnIOError;
            }
            _restorePending = false;
        }
    }
    _brightness = level;
    _panelPower = power;
    return kIOReturnSuccess;
}

struct NVProbeTopologyScratch {
    struct NvKmsKapiDynamicDisplayParams dyn;
    struct NvKmsKapiStaticDisplayInfo prevSi;
    struct NvKmsKapiStaticDisplayInfo filtSi;
    struct NvKmsKapiStaticDisplayInfo si;
    struct NvKmsKapiStaticDisplayInfo chosenStatic;
    struct NvKmsKapiDisplayMode kapiMode;
    NvKmsKapiDisplay displays[NV_DPY_ID_MAX_DPYS_IN_LIST];
    NvKmsKapiConnector otherConnectors[NVKMS_KAPI_MAX_HEADS];
};

static uint32_t findConnectorInfo(const NVRMOpenAdapter *adapter,
                                  NvKmsKapiConnector handle,
                                  const NVRMConnectorEntry **outEntry) {
    if (adapter == nullptr || handle == 0) {
        return 0U;
    }
    for (uint32_t i = 0; i < adapter->connectorCount; ++i) {
        if (adapter->connectors[i].handle == handle) {
            if (outEntry != nullptr) {
                *outEntry = &adapter->connectors[i];
            }
            return adapter->connectors[i].portId;
        }
    }
    return 0U;
}

static bool isInternalPanel(const NvKmsKapiStaticDisplayInfo &info, const NVRMConnectorEntry *connector) {
    if (!info.internal || info.isDpMST || !connector) {
        return false;
    }
    return connector->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP ||
           connector->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_LVDS;
}

static bool connectorsIncompatible(const NVRMOpenAdapter *adapter, NvKmsKapiConnector a, NvKmsKapiConnector b) {
    if (adapter == nullptr || a == 0 || b == 0) {
        return false;
    }
    if (a == b) {
        return true;
    }
    const NVRMConnectorEntry *ea = nullptr;
    const NVRMConnectorEntry *eb = nullptr;
    (void)findConnectorInfo(adapter, a, &ea);
    (void)findConnectorInfo(adapter, b, &eb);
    if (ea != nullptr && eb != nullptr) {
        if (ea->physicalIndex == eb->physicalIndex) {
            return true;
        }
        for (uint32_t i = 0; i < ea->numIncompatible; ++i) {
            if (ea->incompatibleHandles[i] == b) {
                return true;
            }
        }
        for (uint32_t i = 0; i < eb->numIncompatible; ++i) {
            if (eb->incompatibleHandles[i] == a) {
                return true;
            }
        }
    }
    return false;
}

static IODeviceMemory *allocOfflineRange(NVRMOpenAdapter *adapter) {
    constexpr uint64_t bytes = 65536ULL;
    constexpr uint32_t flags = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_CPU_VISIBLE | NVRM_MEM_FLAG_CONTIGUOUS;
    NVRMMemoryDesc desc {};
    NVRMMemoryHandle *mem = nullptr;
    if (NVRMOpenRegistry::rmMemoryAlloc(adapter, bytes, flags, &mem, &desc) != kIOReturnSuccess || !mem) {
        return nullptr;
    }
    uint64_t base = 0, length = 0;
    if (desc.sizeBytes >= bytes &&
        NVRMOpenRegistry::lookupKernelMappingPhys(desc.kernelCpuAddr, &base, &length, true) &&
        base == desc.bar1BusAddr &&
        scanoutRangeFits(adapter->info.bar1PhysAddr, adapter->info.bar1Length, base, length, bytes)) {
        memset(desc.kernelCpuAddr, 0, bytes);
        __asm__ volatile("sfence" ::: "memory");
        if (auto *range = makeScanoutRange(adapter, base, bytes, nullptr, nullptr, mem)) {
            return range;
        }
    }
    NVRMOpenRegistry::rmMemoryRelease(adapter, mem);
    return nullptr;
}

NVDADisplayFramebuffer *NVDADisplayFramebuffer::withAdapter(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    if (adapter == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return nullptr;
    }
    uint32_t legacyNvdaFb = 0U;
    PE_parse_boot_argn("nvrm_legacy_nvda_fb", &legacyNvdaFb, sizeof(legacyNvdaFb));
    NVDADisplayFramebuffer *fb = legacyNvdaFb
                                     ? OSTypeAlloc(NVDADisplayFramebuffer)
                                     : static_cast<NVDADisplayFramebuffer *>(OSTypeAlloc(NVDisplayFramebufferAMD));
    if (fb == nullptr) {
        return nullptr;
    }
    if (!fb->init()) {
        fb->release();
        return nullptr;
    }
    static constexpr uint32_t kInitialDetailedModeCapacity = 256U;
    fb->_refreshLock = IOLockAlloc();
    fb->_fbLock = IOLockAlloc();
    fb->_ddcLock = IOLockAlloc();
    fb->_vblLock = IOSimpleLockAlloc();
    fb->_modes = static_cast<NVDisplayModeEntry *>(IOMallocZero(sizeof(NVDisplayModeEntry) * kMaxDisplayModes));
    fb->_detailedModes = static_cast<NVDetailedModeEntry *>(
        IOMallocZero(sizeof(NVDetailedModeEntry) * kInitialDetailedModeCapacity));
    fb->_detailedModeCapacity = (fb->_detailedModes != nullptr) ? kInitialDetailedModeCapacity : 0U;
    fb->_gammaCache = static_cast<uint16_t *>(IOMallocZero(sizeof(uint16_t) * 3U * kMaxGammaEntries));
    if (fb->_refreshLock == nullptr ||
        fb->_fbLock == nullptr ||
        fb->_ddcLock == nullptr ||
        fb->_vblLock == nullptr ||
        fb->_modes == nullptr ||
        fb->_detailedModes == nullptr ||
        fb->_gammaCache == nullptr) {
        fb->release();
        return nullptr;
    }
    fb->_adapter = adapter;
    fb->_headIndex = headIndex;
    return fb;
}

void NVDADisplayFramebuffer::free() {
    OSSafeReleaseNULL(_panelHandler);
    if (_paramHandler != nullptr) {
        _paramHandler->detachFramebuffer();
        OSSafeReleaseNULL(_paramHandler);
    }
    OSSafeReleaseNULL(_bootRange);
    if (_offlineRange) {
        OSSafeReleaseNULL(_offlineRange);
        NVRMOpenRegistry::drainScanoutBackings(_adapter, nullptr, false);
    }
    if (_gammaCache != nullptr) {
        IOFree(_gammaCache, sizeof(uint16_t) * 3U * kMaxGammaEntries);
        _gammaCache = nullptr;
    }
    if (_detailedModes != nullptr) {
        IOFree(_detailedModes, sizeof(NVDetailedModeEntry) * _detailedModeCapacity);
        _detailedModes = nullptr;
        _detailedModeCapacity = 0U;
    }
    if (_modes != nullptr) {
        IOFree(_modes, sizeof(NVDisplayModeEntry) * kMaxDisplayModes);
        _modes = nullptr;
    }
    if (_vblLock != nullptr) {
        IOSimpleLockFree(_vblLock);
        _vblLock = nullptr;
    }
    if (_refreshLock != nullptr) {
        IOLockFree(_refreshLock);
        _refreshLock = nullptr;
    }
    if (_ddcLock != nullptr) {
        IOLockFree(_ddcLock);
        _ddcLock = nullptr;
    }
    if (_fbLock != nullptr) {
        IOLockFree(_fbLock);
        _fbLock = nullptr;
    }
    _adapter = nullptr;
    super::free();
}

unsigned long NVDADisplayFramebuffer::initialPowerStateForDomainState(IOPMPowerFlags domainState) {
    return (domainState & kIOPMPowerOn) ? 2UL : 0UL;
}

unsigned long NVDADisplayFramebuffer::powerStateForDomainState(IOPMPowerFlags capabilities) {
    return (capabilities & kIOPMPowerOn) ? getPowerState() : 0UL;
}

void NVDADisplayFramebuffer::prepareDisplay() {
    // Detect UEFI boot console ownership independently of NVKMS mode count so head 0 reports isConsoleDevice().
    if (_headIndex == 0 && _adapter != nullptr) {
        PE_Video consoleInfo {};
        if (NVRMOpenRegistry::adapterOwnsBootConsole(_adapter, &consoleInfo)) {
            _ownsBootConsole = true;
            const uint64_t pitch = consoleInfo.v_rowBytes;
            const uint64_t height = consoleInfo.v_height;
            if (consoleInfo.v_width <= UINT16_MAX &&
                height <= UINT16_MAX &&
                consoleInfo.v_depth == 32 &&
                pitch >= 4ULL * consoleInfo.v_width &&
                pitch <= UINT32_MAX) {
                const uint64_t bytes = pitch * height;
                const uint64_t base = consoleInfo.v_baseAddr;
                if (!(bytes & PAGE_MASK) &&
                    scanoutRangeFits(_adapter->info.bar1PhysAddr, _adapter->info.bar1Length, base, bytes, bytes)) {
                    _bootRange = IODeviceMemory::withRange(base, bytes);
                }
            }
        }
    }

    refreshDisplayState(0, false);
}

bool NVDADisplayFramebuffer::start(IOService *provider) {
    if (provider) {
        // Publish dependent ID/index before IOFramebuffer::start() links the shared IOFBController.
        setProperty(kIOFBDependentIDKey, provider->getRegistryEntryID(), 64);
        setProperty(kIOFBDependentIndexKey, static_cast<uint64_t>(_headIndex), 32);
    }
    _offlineRange = allocOfflineRange(_adapter);
    updatePanelHandler();
    if (!super::start(provider)) {
        {
            NVScopedLock refreshGuard(_refreshLock);
            NVScopedLock fbGuard(_fbLock);
            _stopping = true;
            _hasBacklight = false;
        }
        updatePanelHandler();
        return false;
    }

    NVDisplayParameterHandler *handler = NVDisplayParameterHandler::withFramebuffer(this);
    if (handler != nullptr) {
        if (handler->attach(this)) {
            if (handler->start(this)) {
                bool installed = false;
                {
                    NVScopedLock fbGuard(_fbLock);
                    if (!_stopping && _paramHandler == nullptr) {
                        _paramHandler = handler;
                        handler->retain();
                        installed = true;
                    }
                }
                if (installed) {
                    handler->registerService();
                } else {
                    handler->detachFramebuffer();
                    handler->stop(this);
                    handler->detach(this);
                }
            } else {
                handler->detachFramebuffer();
                handler->detach(this);
            }
        } else {
            handler->detachFramebuffer();
        }
        handler->release();
    }
    return true;
}

void NVDADisplayFramebuffer::stop(IOService *provider) {
    NVDisplayParameterHandler *paramHandler = nullptr;
    NVHeadTeardownHandles td {};
    {
        NVScopedLock refreshGuard(_refreshLock);
        NVScopedLock fbGuard(_fbLock);
        _stopping = true;
        _hasBacklight = false;
        paramHandler = _paramHandler;
        _paramHandler = nullptr;
        unregisterVblankLocked();
        for (auto &slot : _vblIntr) {
            clearVblankSlotLocked(slot);
        }
        _connectIntr.proc = nullptr;
        _connectIntr.target = nullptr;
        _connectIntr.ref = nullptr;
        _connectIntr.enabled = false;
        disableNvkmsHeadLocked(td);
    }
    if (paramHandler != nullptr) {
        paramHandler->detachFramebuffer();
        paramHandler->terminate(kIOServiceRequired);
        paramHandler->release();
    }
    releaseHeadTeardownHandles(td);

    NVRMOpenRegistry::nvkmsResetBacklight(_adapter, _headIndex);
    updatePanelHandler();
    super::stop(provider);
    fFrameBuffer = nullptr;
    OSSafeReleaseNULL(fVramMap);
    OSSafeReleaseNULL(userAccessRanges);
    IODeviceMemory *offline = nullptr;
    IODeviceMemory *boot = nullptr;
    {
        NVScopedLock fbGuard(_fbLock);
        boot = _bootRange;
        _bootRange = nullptr;
        offline = _offlineRange;
        _offlineRange = nullptr;
    }
    OSSafeReleaseNULL(boot);
    OSSafeReleaseNULL(offline);
    NVNvkmsDeviceRef devRef(_adapter);
    NVRMOpenRegistry::drainScanoutBackings(_adapter, devRef.get(), false);
}

void NVDADisplayFramebuffer::dispatchVblankInterrupt() {
    IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
    if (_vblDraining) {
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        return;
    }
    ++_vblDispatchInFlight;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
    for (auto &slot : _vblIntr) {
        s = IOSimpleLockLockDisableInterrupt(_vblLock);
        const auto proc = slot.enabled ? slot.proc : nullptr;
        OSObject *target = slot.target;
        void *ref = slot.ref;
        if (proc) {
            ++slot.inFlight;
        }
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        if (proc) {
            proc(target, ref);
            s = IOSimpleLockLockDisableInterrupt(_vblLock);
            const bool drained = --slot.inFlight == 0U && !slot.proc;
            IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
            if (drained) {
                thread_wakeup(&slot.inFlight);
            }
        }
    }
    s = IOSimpleLockLockDisableInterrupt(_vblLock);
    const bool drained = --_vblDispatchInFlight == 0U && _vblDraining;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
    if (drained) {
        thread_wakeup(&_vblDispatchInFlight);
    }
}

void NVDADisplayFramebuffer::nvkmsVblankCallback(NvU64 clientData, NvU64) {
    auto *self = reinterpret_cast<NVDADisplayFramebuffer *>(static_cast<uintptr_t>(clientData));
    if (self) {
        self->dispatchVblankInterrupt();
    }
}

void NVDADisplayFramebuffer::rmVblankCallback(void *parm1, void *) {
    auto *self = static_cast<NVDADisplayFramebuffer *>(parm1);
    if (self) {
        self->dispatchVblankInterrupt();
    }
}

void NVDADisplayFramebuffer::clearVblankSlotLocked(NVDisplayInterruptSlot &slot) {
    IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
    slot.proc = nullptr;
    slot.enabled = false;
    // An interrupt can already hold the caller's raw target and refCon.
    while (slot.inFlight) {
        assert_wait(&slot.inFlight, THREAD_UNINT);
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        thread_block(THREAD_CONTINUE_NULL);
        s = IOSimpleLockLockDisableInterrupt(_vblLock);
    }
    slot.target = nullptr;
    slot.ref = nullptr;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
}

IOReturn NVDADisplayFramebuffer::syncRmVblankRoutingLocked() {
    if (_vblankHandle || !_adapter) {
        return kIOReturnSuccess;
    }
    bool subscribed = false;
    bool enabled = false;
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
    for (const auto &slot : _vblIntr) {
        if (slot.proc) {
            subscribed = true;
            enabled |= slot.enabled;
        }
    }
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);

    // RM addresses a hardware head. A subscription can precede the first committed modeset.
    NVNvkmsDeviceRef devRef(_adapter);
    uint32_t hwHead = NV_INVALID_HEAD;
    if (subscribed && !_dpmsOff && devRef.get() && !__atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        hwHead = NVRMOpenRegistry::getNvkmsPrimaryHwHead(devRef.get(), _headIndex);
    }
    if (_rmVblankHandle && (_rmVblankHwHead != hwHead || hwHead >= _adapter->numHwHeads)) {
        unregisterVblankLocked();
    }
    if (hwHead >= _adapter->numHwHeads) {
        return kIOReturnSuccess;
    }
    const bool binding = !_rmVblankHandle;
    if (binding) {
        const IOReturn rc = NVRMOpenRegistry::rmRegisterVblankCallback(
            _adapter, hwHead, &NVDADisplayFramebuffer::rmVblankCallback, this, nullptr, &_rmVblankHandle);
        if (rc != kIOReturnSuccess) {
            NVRM_LOG("head[%u]: RM VBL registration failed on hardware head %u (0x%x)", _headIndex, hwHead, rc);
            return rc;
        }
        _rmVblankHwHead = hwHead;
        NVRM_DBG("head[%u]: RM VBL on hardware head %u", _headIndex, hwHead);
    }
    // A modeset may disarm the hardware interrupt without changing the head assignment.
    const IOReturn rc = NVRMOpenRegistry::rmSetVblankNotification(_adapter, _rmVblankHandle, enabled);
    if (rc != kIOReturnSuccess) {
        NVRM_LOG("head[%u]: RM VBL notification failed (0x%x)", _headIndex, rc);
        if (binding) {
            unregisterVblankLocked();
        }
    }
    return rc;
}

void NVDADisplayFramebuffer::unregisterVblankLocked() {
    IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
    _vblDraining = true;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
    if (_vblankHandle && _adapter) {
        NVNvkmsDeviceRef devRef(_adapter);
        auto *dev = devRef.get();
        if (dev &&
            !__atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE) &&
            _adapter->nvkmsKapiTable.unregisterVblankIntrCallback) {
            _adapter->nvkmsKapiTable.unregisterVblankIntrCallback(dev, _headIndex, _vblankHandle);
        }
        _vblankHandle = nullptr;
    }
    if (_rmVblankHandle && _adapter) {
        NVRMOpenRegistry::rmUnregisterVblankCallback(_adapter, _rmVblankHandle);
        _rmVblankHandle = 0;
        _rmVblankHwHead = NV_INVALID_HEAD;
    }
    // A dispatch can be between slots even when neither slot has an outstanding callback.
    s = IOSimpleLockLockDisableInterrupt(_vblLock);
    while (_vblDispatchInFlight) {
        assert_wait(&_vblDispatchInFlight, THREAD_UNINT);
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        thread_block(THREAD_CONTINUE_NULL);
        s = IOSimpleLockLockDisableInterrupt(_vblLock);
    }
    _vblDraining = false;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
}

bool NVDADisplayFramebuffer::probeTopologyFromNvkms(NvKmsKapiDisplay filterDisplay,
                                                    NVDisplayTopologySnapshot *outSnap) {
    if (_adapter == nullptr ||
        outSnap == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        _adapter->displayTopologyLock == nullptr) {
        return false;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return false;
    }
    memset(outSnap, 0, sizeof(*outSnap));

    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    if (!kapi.getDisplays || !kapi.getStaticDisplayInfo || !kapi.getDynamicDisplayInfo) {
        return false;
    }

    auto *scratch = static_cast<NVProbeTopologyScratch *>(IOMallocZero(sizeof(NVProbeTopologyScratch)));
    if (scratch == nullptr) {
        return false;
    }

    bool probed = false;
    do {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        if (!_adapter->nvkmsKapiReady ||
            _adapter->nvkmsKapiDevice != dev ||
            __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            break;
        }
        const NvKmsKapiDisplay prevAssigned = _adapter->headAssignedDisplay[_headIndex];

        // Skip untouched active heads when an unrelated display fires a hotplug event.
        if (filterDisplay != 0 && prevAssigned != 0 && prevAssigned != filterDisplay) {
            if (kapi.getStaticDisplayInfo(dev, prevAssigned, &scratch->prevSi) &&
                kapi.getStaticDisplayInfo(dev, filterDisplay, &scratch->filtSi) &&
                !connectorsIncompatible(_adapter, scratch->prevSi.connectorHandle, scratch->filtSi.connectorHandle)) {
                break;
            }
        }

        // A growing list can return success with only a new count. Fetch the entire ID space in one call.
        NvU32 numDisplays = NV_DPY_ID_MAX_DPYS_IN_LIST;
        if (!kapi.getDisplays(dev, &numDisplays, scratch->displays) || numDisplays > NV_DPY_ID_MAX_DPYS_IN_LIST) {
            break;
        }

        // Check which connector handles are currently claimed by other heads to avoid DP++ / resource conflicts.
        for (uint32_t h = 0; h < _adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
            if (h == _headIndex) {
                continue;
            }
            const NvKmsKapiDisplay otherDpy = _adapter->headAssignedDisplay[h];
            if (otherDpy != 0) {
                memset(&scratch->si, 0, sizeof(scratch->si));
                if (kapi.getStaticDisplayInfo(dev, otherDpy, &scratch->si)) {
                    scratch->otherConnectors[h] = scratch->si.connectorHandle;
                }
            }
        }

        NvKmsKapiDisplay chosenDisplay = 0;
        bool chosenValid = false;

        // Keep a live assignment, then prefer the panel on the first eligible head.
        for (uint32_t pass = prevAssigned ? 0U : 1U; pass < 3U && !chosenValid; ++pass) {
            for (NvU32 i = 0; i < numDisplays; ++i) {
                const NvKmsKapiDisplay dpy = scratch->displays[i];
                if ((pass == 0) != (dpy == prevAssigned)) {
                    continue;
                }

                // Skip displays already bound to another head.
                bool claimedByOther = false;
                for (uint32_t h = 0; h < _adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
                    if (h != _headIndex && _adapter->headAssignedDisplay[h] == dpy) {
                        claimedByOther = true;
                        break;
                    }
                }
                if (claimedByOther) {
                    continue;
                }

                memset(&scratch->si, 0, sizeof(scratch->si));
                if (!kapi.getStaticDisplayInfo(dev, dpy, &scratch->si) ||
                    !(scratch->si.headMask & (1U << _headIndex))) {
                    continue;
                }
                const NVRMConnectorEntry *connector = nullptr;
                findConnectorInfo(_adapter, scratch->si.connectorHandle, &connector);
                const bool panel = isInternalPanel(scratch->si, connector);
                if ((pass == 1 && !panel) || (pass == 2 && panel)) {
                    continue;
                }
                if (scratch->si.internal && (!panel || !NVRMOpenRegistry::nvkmsOwnsPanel(_adapter, dpy))) {
                    continue;
                }
                bool conflict = false;
                for (uint32_t h = 0; h < _adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
                    if (scratch->otherConnectors[h] &&
                        connectorsIncompatible(_adapter, scratch->si.connectorHandle, scratch->otherConnectors[h])) {
                        conflict = true;
                        break;
                    }
                }
                if (conflict) {
                    continue;
                }

                memset(&scratch->dyn, 0, sizeof(scratch->dyn));
                scratch->dyn.handle = dpy;
                if (!kapi.getDynamicDisplayInfo(dev, &scratch->dyn) || !scratch->dyn.connected) {
                    continue;
                }

                outSnap->internal = panel;
                chosenDisplay = dpy;
                scratch->chosenStatic = scratch->si;
                chosenValid = true;
                break;
            }
        }

        if (chosenValid) {
            _adapter->headAssignedDisplay[_headIndex] = chosenDisplay;
            outSnap->connected = true;
            outSnap->displayHandle = chosenDisplay;
            outSnap->connectorHandle = scratch->chosenStatic.connectorHandle;
            outSnap->vrrSupported = (scratch->dyn.vrrSupported != NV_FALSE);
            if (scratch->dyn.edid.bufferSize > 0) {
                outSnap->edidLength = (scratch->dyn.edid.bufferSize <= NVKMS_KAPI_EDID_BUFFER_SIZE)
                                          ? scratch->dyn.edid.bufferSize
                                          : NVKMS_KAPI_EDID_BUFFER_SIZE;
                memcpy(outSnap->edidData, scratch->dyn.edid.buffer, outSnap->edidLength);
            }

            const NVRMConnectorEntry *ce = nullptr;
            outSnap->portId = findConnectorInfo(_adapter, scratch->chosenStatic.connectorHandle, &ce);
            if (ce != nullptr) {
                outSnap->physicalIndex = ce->physicalIndex;
                outSnap->signalFormat = ce->signalFormat;
                outSnap->connectorType = ce->type;
            }

            if (outSnap->internal) {
                outSnap->hasBacklight =
                    NVRMOpenRegistry::nvkmsProbeBacklight(_adapter,
                                                          chosenDisplay,
                                                          _headIndex,
                                                          outSnap->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP,
                                                          &outSnap->brightnessPercent);
            }

            enum NvKmsDpyVRRType dynVrrType = NVKMS_DPY_VRR_TYPE_NONE;
            bool dynSupportsHdr = false;
            uint32_t dynMaxPclkKHz = 0U;
            const bool haveDynData = NVRMOpenRegistry::nvkmsQueryDpyDynamicData(
                _adapter, chosenDisplay, &dynVrrType, &dynSupportsHdr, &dynMaxPclkKHz);
            if (haveDynData) {
                outSnap->vrrType = dynVrrType;
                if (dynVrrType != NVKMS_DPY_VRR_TYPE_NONE) {
                    outSnap->vrrSupported = true;
                }
                outSnap->hdrSupported = dynSupportsHdr;
                outSnap->maxPixelClockKHz = dynMaxPclkKHz;
            }

            const bool isDp = (outSnap->signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP);
            bool edidHdrSupported = false;
            parseEdidVrrAndHdrCaps(outSnap->edidData,
                                   outSnap->edidLength,
                                   isDp,
                                   outSnap->vrrSupported,
                                   &outSnap->vrrMinHz,
                                   &outSnap->vrrMaxHz,
                                   &edidHdrSupported,
                                   &outSnap->hasEdidHdrMeta,
                                   &outSnap->defaultHdrMeta);
            if (!haveDynData && edidHdrSupported) {
                outSnap->hdrSupported = true;
            }
            for (uint32_t p = 0; p < _adapter->physicalPortCount; ++p) {
                NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[p];
                if (pe.boundHead == static_cast<int32_t>(_headIndex) && pe.portId != outSnap->portId) {
                    pe.boundHead = -1;
                    pe.connected = false;
                    pe.connectedDisplay = 0;
                    pe.activeSignalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
                }
                if (pe.portId == outSnap->portId) {
                    pe.boundHead = static_cast<int32_t>(_headIndex);
                    pe.internal = outSnap->internal;
                    pe.connected = true;
                    pe.connectedDisplay = chosenDisplay;
                    pe.activeSignalFormat = outSnap->signalFormat;
                }
            }

            if (kapi.getDisplayMode != nullptr) {
                for (NvU32 idx = 0; outSnap->modeCount < kMaxDisplayModes; ++idx) {
                    memset(&scratch->kapiMode, 0, sizeof(scratch->kapiMode));
                    NvBool valid = NV_FALSE;
                    NvBool preferred = NV_FALSE;
                    const int more =
                        kapi.getDisplayMode(dev, chosenDisplay, idx, &scratch->kapiMode, &valid, &preferred);
                    if (more < 0) {
                        break;
                    }
                    if (valid && scratch->kapiMode.timings.hVisible > 0 && scratch->kapiMode.timings.vVisible > 0) {
                        NVDisplayModeEntry &m = outSnap->modes[outSnap->modeCount];
                        memset(&m, 0, sizeof(m));
                        m.modeId = static_cast<IODisplayModeID>(outSnap->modeCount + 1U);
                        m.width = scratch->kapiMode.timings.hVisible;
                        m.height = scratch->kapiMode.timings.vVisible;
                        // NVKMS refreshRate is in milli-Hz; convert to 16.16 fixed-point Hz.
                        const uint64_t hz16_16 =
                            (static_cast<uint64_t>(scratch->kapiMode.timings.refreshRate) << 16) / 1000ULL;
                        m.refreshHz16_16 = static_cast<uint32_t>(hz16_16);
                        m.strideBytes = alignPitch256(m.width, 4U);
                        m.hasKapiMode = true;
                        m.preferred = (preferred != NV_FALSE);
                        m.kapiMode = scratch->kapiMode;
                        outSnap->modeCount++;
                    }
                    if (more == 0) {
                        break;
                    }
                }
            }
        } else {
            _adapter->headAssignedDisplay[_headIndex] = 0;
            for (uint32_t p = 0; p < _adapter->physicalPortCount; ++p) {
                NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[p];
                if (pe.boundHead == static_cast<int32_t>(_headIndex)) {
                    pe.boundHead = -1;
                    pe.connected = false;
                    pe.connectedDisplay = 0;
                    pe.activeSignalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
                }
            }
        }

        if (!outSnap->internal && _internalPanel) {
            NVRMOpenRegistry::nvkmsResetBacklight(_adapter, _headIndex);
        }
        probed = true;
    } while (false);

    IOFree(scratch, sizeof(NVProbeTopologyScratch));
    return probed;
}

void NVDADisplayFramebuffer::applyTopologySnapshot(const NVDisplayTopologySnapshot &snap, bool *outChanged) {
    const bool prevConnected = _connected;
    const NvKmsKapiDisplay prevDisplay = _displayHandle;
    const bool prevVrrSupported = _vrrSupported;
    const bool prevHdrSupported = _hdrSupported;
    const NvKmsConnectorSignalFormat prevSignalFormat = _signalFormat;
    const bool displayReplaced = !snap.connected || (prevDisplay != snap.displayHandle);

    const bool samePanel = _internalPanel &&
                           snap.internal &&
                           prevDisplay == snap.displayHandle &&
                           _connectorHandle == snap.connectorHandle;
    const bool panelChanged =
        (_internalPanel && !samePanel) || _internalPanel != snap.internal || _hasBacklight != snap.hasBacklight;
    if (!samePanel) {
        _brightnessValid = false;
        _restorePending = false;
    }
    if (snap.hasBacklight && !_brightnessValid) {
        _brightnessValid = true;
        _brightness = (snap.brightnessPercent * kPanelMax + 50U) / 100U;
        _panelPower = kIODisplayPowerStateOn;
    }
    _internalPanel = snap.internal;
    _hasBacklight = snap.hasBacklight;
    _connected = snap.connected;
    _vrrSupported = snap.vrrSupported;
    _vrrType = snap.vrrType;
    _vrrMinHz = snap.vrrMinHz;
    _vrrMaxHz = snap.vrrMaxHz;
    _maxPixelClockKHz = snap.maxPixelClockKHz;
    _hdrSupported = snap.hdrSupported;
    _hasEdidHdrMeta = snap.hasEdidHdrMeta;
    _defaultHdrMeta = snap.defaultHdrMeta;

    if (!_vrrSupported || displayReplaced) {
        _vrrAttrEnabled = false;
        _modeVrrActive = false;
        _activeVbe = 0U;
        _activeVrrMaxStretch = 0U;
        _activeVrrMaxShrink = 0U;
    }
    if (!_hdrSupported || displayReplaced) {
        _hdrEnabled = false;
        _modeHdrActive = false;
        _hdrEotf = NVKMS_INFOFRAME_EOTF_SDR_GAMMA;
        memset(&_hdrMeta, 0, sizeof(_hdrMeta));
        _activeColorimetry = kIOColorimetryNativeRGB;
        _activeDynamicRange = kIODynamicRangeSDR;
    }
    if (displayReplaced) {
        _detailedModeCount = 0;
        _colorBpc = 8U;
        _pixelEncoding = kIOPixelEncodingRGB444;
    }
    _displayHandle = snap.displayHandle;
    _connectorHandle = snap.connectorHandle;
    _portId = snap.portId;
    _physicalIndex = snap.physicalIndex;
    _signalFormat = snap.signalFormat;
    _connectorType = snap.connectorType;
    _edidLength = snap.edidLength;
    if (_edidLength > 0) {
        memcpy(_edidData, snap.edidData, _edidLength);
    }
    _modeCount = (snap.modeCount <= kMaxDisplayModes) ? snap.modeCount : kMaxDisplayModes;
    if (_modeCount > 0) {
        memcpy(_modes, snap.modes, sizeof(NVDisplayModeEntry) * _modeCount);
    }
    _usingBootConsoleFallback = false;

    // Fall back to UEFI boot console geometry on head 0 only if NVKMS found no modes on a console-owning GPU.
    if (_modeCount == 0 &&
        _bootRange &&
        _adapter != nullptr &&
        !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE)) {
        PE_Video consoleInfo {};
        if (NVRMOpenRegistry::adapterOwnsBootConsole(_adapter, &consoleInfo) &&
            consoleInfo.v_baseAddr == _bootRange->getPhysicalSegment(0, nullptr) &&
            consoleInfo.v_width <= UINT16_MAX &&
            consoleInfo.v_height <= UINT16_MAX &&
            consoleInfo.v_depth == 32 &&
            consoleInfo.v_rowBytes >= 4ULL * consoleInfo.v_width &&
            consoleInfo.v_rowBytes <= UINT32_MAX &&
            consoleInfo.v_rowBytes * consoleInfo.v_height == _bootRange->getLength()) {
            _usingBootConsoleFallback = true;
            NVDisplayModeEntry &m = _modes[_modeCount++];
            memset(&m, 0, sizeof(m));
            m.modeId = 1;
            m.width = static_cast<uint32_t>(consoleInfo.v_width);
            m.height = static_cast<uint32_t>(consoleInfo.v_height);
            m.strideBytes = static_cast<uint32_t>(consoleInfo.v_rowBytes);
            m.preferred = true;
        }
    }

    if (_modeCount > 0) {
        IODisplayModeID nextMode = _modes[0].modeId;
        for (uint32_t i = 0; i < _modeCount; ++i) {
            if (_modes[i].preferred) {
                nextMode = _modes[i].modeId;
                break;
            }
        }
        // Preserve the current mode ID when the same display remains attached and the mode still exists.
        if (prevConnected && prevDisplay == _displayHandle && findModeLocked(_currentModeId) != nullptr) {
            nextMode = _currentModeId;
        }
        _currentModeId = nextMode;
    } else {
        _currentModeId = kOfflineModeId;
    }

    if (_adapter != nullptr && _headIndex < NVKMS_KAPI_MAX_HEADS) {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
        head.activeConnector = _connectorHandle;
        head.activePortId = _portId;
        head.activePhysicalIndex = _physicalIndex;
        head.activeSignalFormat = _signalFormat;
        head.activeConnectorType = _connectorType;
        head.vrrSupported = _vrrSupported;
        head.vrrType = _vrrType;
        head.vrrMinHz = _vrrMinHz;
        head.vrrMaxHz = _vrrMaxHz;
        head.hdrSupported = _hdrSupported;
        if (!_vrrSupported || displayReplaced) {
            head.vrrEnabled = false;
            head.verticalBlankingExtension = 0U;
        }
        if (!_hdrSupported || displayReplaced) {
            head.hdrEnabled = false;
            head.hdrEotf = NVKMS_INFOFRAME_EOTF_SDR_GAMMA;
            memset(&head.hdrMeta, 0, sizeof(head.hdrMeta));
            head.colorimetry = NVKMS_OUTPUT_COLORIMETRY_DEFAULT;
        }
        if (displayReplaced) {
            head.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
            head.colorBpc = NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
            head.layerRotation = NVKMS_ROTATION_0;
            head.lastLoggedOlutTf = 0xFFU;
        }
    }

    if (outChanged != nullptr) {
        *outChanged = panelChanged ||
                      (prevConnected != _connected) ||
                      (prevDisplay != _displayHandle) ||
                      (prevVrrSupported != _vrrSupported) ||
                      (prevHdrSupported != _hdrSupported) ||
                      (prevSignalFormat != _signalFormat);
    }
}

void NVDADisplayFramebuffer::refreshDisplayState(NvKmsKapiDisplay filterDisplay,
                                                 bool notifyListeners,
                                                 bool forceNotify) {
    // Serialize each head through registry publication without blocking framebuffer readers during discovery.
    NVScopedLock refreshGuard(_refreshLock);
    if (_stopping) {
        return;
    }
    auto *snap = static_cast<NVDisplayTopologySnapshot *>(IOMallocZero(sizeof(NVDisplayTopologySnapshot)));
    if (snap == nullptr) {
        return;
    }

    const bool probed = probeTopologyFromNvkms(filterDisplay, snap);
    if (!probed && (notifyListeners || !_bootRange)) {
        IOFree(snap, sizeof(NVDisplayTopologySnapshot));
        return;
    }

    NVHeadTeardownHandles td {};
    IOFBInterruptProc proc = nullptr;
    OSObject *target = nullptr;
    void *ref = nullptr;
    bool intrEnabled = false;
    bool changed = false;
    uint8_t connectedMask = 0;

    NVScopedLock fbGuard(_fbLock);
    const bool identityChanged = _internalPanel != snap->internal;
    const bool displayReplaced = !snap->connected || (_displayHandle != snap->displayHandle);
    NVDisplayParameterHandler *resetParamHandler = nullptr;
    if (displayReplaced && _paramHandler != nullptr) {
        resetParamHandler = _paramHandler;
        resetParamHandler->retain();
    }
    NVPanelParameters *retired = nullptr;
    if (_panelHandler &&
        (!snap->hasBacklight || snap->displayHandle != _displayHandle || snap->connectorHandle != _connectorHandle)) {
        retired = _panelHandler;
        _panelHandler = nullptr;
    }
    applyTopologySnapshot(*snap, &changed);
    if (notifyListeners && !_connected && !_usingBootConsoleFallback) {
        disableNvkmsHeadLocked(td);
    }
    proc = _connectIntr.proc;
    target = _connectIntr.target;
    ref = _connectIntr.ref;
    intrEnabled = _connectIntr.enabled;
    const bool connected = _connected || _usingBootConsoleFallback;
    fbGuard.unlock();

    if (resetParamHandler != nullptr) {
        resetParamHandler->resetForDisplayChange();
        resetParamHandler->release();
    }

    if (identityChanged) {
        if (snap->internal) {
            uint32_t type = 2;
            setProperty("connector-type", &type, sizeof(type));
            setProperty("built-in", this, 0);
        } else {
            removeProperty("built-in");
            removeProperty("connector-type");
        }
    }
    if (notifyListeners && _adapter) {
        NVScopedLock adapterGuard(_adapter->adapterLock);
        uint8_t nextMask = _adapter->info.displayConnectedMask;
        if (connected) {
            nextMask |= static_cast<uint8_t>(1U << _headIndex);
        } else {
            nextMask &= static_cast<uint8_t>(~(1U << _headIndex));
        }
        __atomic_store_n(&_adapter->info.displayConnectedMask, nextMask, __ATOMIC_RELEASE);
        connectedMask = nextMask;
    }

    refreshGuard.unlock();
    IOFree(snap, sizeof(NVDisplayTopologySnapshot));
    releaseHeadTeardownHandles(td);
    if (retired || (notifyListeners && changed)) {
        updatePanelHandler(retired);
    }

    if (changed) {
        publishControllerProperties();
    }

    if (notifyListeners && _adapter) {
        if (_adapter->pciDevice != nullptr) {
            _adapter->pciDevice->setProperty("NVDisplayConnectedMask", static_cast<uint64_t>(connectedMask), 32);
        }
        if (changed) {
            NVRMOpenRegistry::notifyAdapterEvents(_adapter, NVRM_EVENT_MASK_DISPLAY_HOTPLUG);
            NVRMOpenRegistry::nvkmsNotifyHeadEvent(_adapter, _headIndex, NVRM_DISPLAY_EVENT_HOTPLUG, connectedMask);
        }
    }
    if (notifyListeners && (changed || forceNotify) && intrEnabled && proc != nullptr) {
        proc(target, ref);
    }
}

void NVDADisplayFramebuffer::handleHotplugEvent(NvKmsKapiDisplay changedDisplay) {
    if (!_fbLock) {
        return;
    }
    refreshDisplayState(changedDisplay, true);
}

void NVDADisplayFramebuffer::clearTopologyAssignment() {
    if (_adapter == nullptr || _headIndex >= NVKMS_KAPI_MAX_HEADS || _adapter->displayTopologyLock == nullptr) {
        return;
    }
    NVScopedLock topoGuard(_adapter->displayTopologyLock);
    _adapter->headAssignedDisplay[_headIndex] = 0;
    for (uint32_t p = 0; p < _adapter->physicalPortCount; ++p) {
        NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[p];
        if (pe.boundHead == static_cast<int32_t>(_headIndex)) {
            pe.boundHead = -1;
            pe.connected = false;
            pe.connectedDisplay = 0;
            pe.activeSignalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
        }
    }
}

void NVDADisplayFramebuffer::handleSystemWake() {
    if (!_fbLock) {
        return;
    }
    // nvKmsResume does not restore modes or re-probe HDMI; re-probe all displays and restore active mode.
    refreshDisplayState(0, true, true);
    NVHeadTeardownHandles td {};
    NVScopedLock fbGuard(_fbLock);
    if (!_stopping && !_dpmsOff && _connected && _currentModeId != kOfflineModeId) {
        const NVDisplayModeEntry *m = findModeLocked(_currentModeId);
        if (m != nullptr) {
            (void)applyNvkmsMode(*m, _currentDepth, td);
        }
    }
    fbGuard.unlock();
    releaseHeadTeardownHandles(td);
}

bool NVDADisplayFramebuffer::isInternalDisplay() const {
    if (_fbLock == nullptr) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    return _internalPanel;
}

bool NVDADisplayFramebuffer::isDisplayConnected() const {
    if (_fbLock == nullptr) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    return _connected || _usingBootConsoleFallback;
}

bool NVDADisplayFramebuffer::isVrrSupported() const {
    if (_fbLock == nullptr) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    return _vrrSupported;
}

NvKmsKapiDisplay NVDADisplayFramebuffer::getAssignedDisplayHandle() const {
    if (_fbLock == nullptr) {
        return 0;
    }
    NVScopedLock fbGuard(_fbLock);
    return _displayHandle;
}

bool NVDADisplayFramebuffer::copyAgdcLinkInfo(IODisplayModeID *outModeId,
                                              uint32_t *outPortId,
                                              bool *outActive,
                                              bool *outIsDp,
                                              struct NvKmsKapiDisplayModeTimings *outTimings,
                                              NvKmsKapiDisplay *outDisplayHandle,
                                              uint32_t *outColorBpc,
                                              bool *outHdrEnabled,
                                              uint16_t *outEncoding,
                                              uint32_t *outVbe,
                                              uint16_t *outVrrMaxStretch,
                                              uint16_t *outVrrMaxShrink,
                                              uint16_t *outColorimetry,
                                              uint16_t *outDynamicRange) {
    if (_fbLock == nullptr) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    const bool online = _connected || _usingBootConsoleFallback;
    if (outModeId != nullptr) {
        *outModeId = online ? _currentModeId : -1;
    }
    if (outPortId != nullptr) {
        *outPortId = _portId;
    }
    if (outActive != nullptr) {
        *outActive = online && (_currentModeId != kOfflineModeId) && !_dpmsOff;
    }
    if (outIsDp != nullptr) {
        *outIsDp = (_signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP);
    }
    if (outTimings != nullptr) {
        memset(outTimings, 0, sizeof(*outTimings));
        const NVDisplayModeEntry *m = findModeLocked(_currentModeId);
        if (m != nullptr && m->hasKapiMode) {
            *outTimings = m->kapiMode.timings;
        }
        // The detailed timing table can be replaced while the previous mode is still scanning out.
        if (_adapter && _headIndex < NVKMS_KAPI_MAX_HEADS) {
            NVScopedLock flipGuard(_adapter->displayFlipLock);
            const auto &head = _adapter->heads[_headIndex];
            if (head.modeActive && !head.dpmsOff && head.activeDisplay == _displayHandle) {
                *outTimings = head.activeMode.timings;
            }
        }
    }
    if (outDisplayHandle != nullptr) {
        *outDisplayHandle = _displayHandle;
    }
    if (outColorBpc != nullptr) {
        *outColorBpc = _colorBpc;
    }
    if (outHdrEnabled != nullptr) {
        *outHdrEnabled = _hdrEnabled || _modeHdrActive;
    }
    if (outEncoding) {
        *outEncoding = _pixelEncoding;
    }
    if (outVbe != nullptr) {
        *outVbe = _vrrSupported ? _activeVbe : 0U;
    }
    if (outVrrMaxStretch != nullptr) {
        *outVrrMaxStretch = _vrrSupported ? _activeVrrMaxStretch : 0U;
    }
    if (outVrrMaxShrink != nullptr) {
        *outVrrMaxShrink = _vrrSupported ? _activeVrrMaxShrink : 0U;
    }
    if (outColorimetry != nullptr) {
        *outColorimetry = _activeColorimetry;
    }
    if (outDynamicRange != nullptr) {
        *outDynamicRange = _activeDynamicRange;
    }
    return online;
}

bool NVDADisplayFramebuffer::copyEdidBlock(uint32_t blockIndex, uint8_t outBlock[128]) {
    if (_fbLock == nullptr || outBlock == nullptr) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    const uint32_t offset = blockIndex * 128U;
    if (!_connected || offset + 128U > _edidLength) {
        return false;
    }
    memcpy(outBlock, _edidData + offset, 128U);
    return true;
}

const NVDADisplayFramebuffer::NVDetailedModeEntry *NVDADisplayFramebuffer::findDetailedModeLocked(
    IODisplayModeID displayMode) const {
    if (displayMode == 0 || displayMode == -1 || displayMode == kOfflineModeId || _detailedModes == nullptr) {
        return nullptr;
    }
    for (uint32_t i = 0; i < _detailedModeCount; ++i) {
        if (_detailedModes[i].mode.modeId == displayMode) {
            return &_detailedModes[i];
        }
    }
    return nullptr;
}

const NVDisplayModeEntry *NVDADisplayFramebuffer::findModeLocked(IODisplayModeID displayMode) const {
    if (displayMode == 0 || displayMode == -1 || displayMode == kOfflineModeId) {
        return nullptr;
    }
    if (displayMode > 0) {
        const uint32_t idx = static_cast<uint32_t>(displayMode) - 1U;
        if (idx < _modeCount) {
            return &_modes[idx];
        }
    }
    const NVDetailedModeEntry *dm = findDetailedModeLocked(displayMode);
    return (dm != nullptr) ? &dm->mode : nullptr;
}

void NVDADisplayFramebuffer::NVHeadTeardownHandles::detachLayers(NVRMHeadDisplayState &head) {
    for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
        activeCachedSurf[i] = head.activeCachedSurf[i];
        retireCachedSurf[i] = head.retireCachedSurf[i];
        head.activeCachedSurf[i] = nullptr;
        head.retireCachedSurf[i] = nullptr;
        head.layerCscActive[i] = false;
        head.layerFmtSwapActive[i] = false;
        head.layerWasFp16[i] = false;
        writeIdentityCscMatrix(&head.layerCscMatrix[i]);
    }
}

bool NVDADisplayFramebuffer::disableNvkmsHeadLocked(NVHeadTeardownHandles &td) {
    if (_adapter == nullptr || _headIndex >= _adapter->numHwHeads) {
        return false;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        if (head.modeActive && !head.dpmsOff) {
            if (dev == nullptr ||
                __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE) ||
                kapi.applyModeSetConfig == nullptr ||
                _adapter->displayFlipScratch == nullptr) {
                return false;
            }
            NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
            memset(scratch, 0, sizeof(*scratch));
            scratch->cfg.headsMask = (1U << _headIndex);
            struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
            initHeadLayerCscDefaults(hc, nullptr);
            hc.modeSetConfig.bActive = NV_FALSE;
            hc.modeSetConfig.numDisplays = 0;
            hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
            hc.flags.activeChanged = NV_TRUE;
            hc.flags.displaysChanged = NV_TRUE;
            if (!kapi.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE) ||
                scratch->reply.flipResult != NV_KMS_FLIP_RESULT_SUCCESS) {
                return false;
            }
            head.flip.quiesce();
        }
        td.dev = devRef.detach();
        td.scanoutSurf = head.scanoutSurf;
        td.scanoutRange = head.scanoutRange;
        head.scanoutSurf = nullptr;
        head.scanoutRange = nullptr;
        td.detachLayers(head);
        head.activeDisplay = 0;
        head.activeScanoutWidth = 0U;
        head.activeScanoutHeight = 0U;
        head.activeScanoutSwapRB = false;
        head.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
        head.colorBpc = NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
        head.colorimetry = NVKMS_OUTPUT_COLORIMETRY_DEFAULT;
        head.hdrEnabled = false;
        head.olutOwnedByPipe = false;
        head.vrrEnabled = false;
        head.verticalBlankingExtension = 0U;
        head.layerRotation = NVKMS_ROTATION_0;
        head.modeActive = false;
        head.dpmsOff = false;
        td.sequence = head.flip.submitted;
        td.notify = true;
    }
    (void)syncRmVblankRoutingLocked();
    return true;
}

void NVDADisplayFramebuffer::releaseHeadTeardownHandles(const NVHeadTeardownHandles &td) {
    if (!_adapter) {
        return;
    }
    if (td.notify) {
        NVRMOpenRegistry::nvkmsNotifyHeadEvent(_adapter, _headIndex, NVRM_DISPLAY_EVENT_MODESET, td.sequence);
    }
    for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
        if (td.retireCachedSurf[i] != nullptr) {
            NVRMOpenRegistry::nvkmsDisplaySurfaceDestroy(_adapter, td.retireCachedSurf[i]);
        }
        if (td.activeCachedSurf[i] != nullptr) {
            NVRMOpenRegistry::nvkmsDisplaySurfaceDestroy(_adapter, td.activeCachedSurf[i]);
        }
    }
    auto *dev = td.dev;
    if (!dev) {
        if (td.scanoutRange) {
            td.scanoutRange->release();
        }
        return;
    }
    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    if (td.scanoutSurf != nullptr && kapi.destroySurface != nullptr) {
        kapi.destroySurface(dev, td.scanoutSurf);
    }
    if (td.scanoutRange) {
        td.scanoutRange->release();
    }
    NVRMOpenRegistry::drainScanoutBackings(_adapter, dev, false);
    NVRMOpenRegistry::releaseNvkmsDevice(_adapter);
}

uint32_t NVDADisplayFramebuffer::computeModeVbeLocked(const struct NvKmsKapiDisplayModeTimings &t) const {
    if (!_vrrSupported || _vrrMinHz == 0U || t.hTotal == 0U || t.vTotal == 0U || t.pixelClockHz == 0U) {
        return 0U;
    }
    const uint64_t totalPx = static_cast<uint64_t>(t.hTotal) * static_cast<uint64_t>(t.vTotal);
    const uint32_t modeHzMilli =
        (t.refreshRate > 0U) ? t.refreshRate : static_cast<uint32_t>((static_cast<uint64_t>(t.pixelClockHz) * 1000ULL) / totalPx);
    // Match NVKMS VRR eligibility: RR >= 1.1 * vrrMinHz, and HDMI requires >= 720p @ >= 50 Hz.
    if (modeHzMilli < _vrrMinHz * 1100U) {
        return 0U;
    }
    const bool isDp = (_signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP);
    if (!isDp && (t.vVisible < 720U || modeHzMilli < 49500U)) {
        return 0U;
    }
    if (_vrrMaxHz > 0U && modeHzMilli > (_vrrMaxHz + 2U) * 1000U) {
        return 0U;
    }
    const uint64_t denom = static_cast<uint64_t>(t.hTotal) * static_cast<uint64_t>(_vrrMinHz);
    if (denom == 0ULL) {
        return 0U;
    }
    const uint64_t maxVTotal = static_cast<uint64_t>(t.pixelClockHz) / denom;
    if (maxVTotal <= t.vTotal) {
        return 0U;
    }
    uint64_t vbe = maxVTotal - t.vTotal;
    const uint32_t vBlank = (t.vTotal > t.vVisible) ? (t.vTotal - t.vVisible) : 0U;
    if (vBlank >= kNVMaxVrrVerticalBlanking) {
        return 0U;
    }
    const uint64_t maxVbe = static_cast<uint64_t>(kNVMaxVrrVerticalBlanking - vBlank);
    if (vbe > maxVbe) {
        vbe = maxVbe;
    }
    if (t.vTotal + vbe > 32767ULL) {
        vbe = (32767ULL > t.vTotal) ? (32767ULL - t.vTotal) : 0ULL;
    }
    return static_cast<uint32_t>(vbe);
}

static void resolveLinkColorConfig(const NVRMOpenAdapter *adapter,
                                   NvKmsConnectorSignalFormat signalFormat,
                                   const NVDisplayModeEntry *entry,
                                   bool wantHdr,
                                   enum NvKmsOutputColorimetry *outColorimetry,
                                   uint32_t *outColorFormat,
                                   uint32_t *outColorBpc) {
    const bool isDp = (signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP);
    const bool isTuring = (adapter != nullptr && adapter->info.arch == NVRM_ARCH_TURING);

    enum NvKmsOutputColorimetry colorimetry = NVKMS_OUTPUT_COLORIMETRY_DEFAULT;
    if (entry != nullptr) {
        if (entry->colorimetry == kIOColorimetryBT2100 || entry->colorimetry == kIOColorimetryBT2020) {
            colorimetry = NVKMS_OUTPUT_COLORIMETRY_BT2100;
        }
    } else if (wantHdr) {
        colorimetry = NVKMS_OUTPUT_COLORIMETRY_BT2100;
    }

    uint32_t reqBpc = (entry != nullptr) ? maskToColorBpc(entry->bitsPerColorComponent) : 0U;
    if (wantHdr && reqBpc < 10U) {
        reqBpc = 10U;
    }
    // Turing EVO3 (nvEvoC5) has supportsHDMI10BPC == FALSE; promote 10bpc on Turing HDMI to 12bpc.
    if (isTuring && !isDp && reqBpc == 10U) {
        reqBpc = 12U;
    }

    uint32_t reqFmt = (entry != nullptr) ? encodingToNvkmsColorFormat(entry->pixelEncoding)
                                         : NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;

    *outColorimetry = colorimetry;
    *outColorFormat = reqFmt;
    *outColorBpc = bpcToNvkmsColorBpc(reqBpc);
}

IOReturn NVDADisplayFramebuffer::applyNvkmsMode(const NVDisplayModeEntry &entry,
                                                IOIndex depth,
                                                NVHeadTeardownHandles &td) {
    if (!_adapter || __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    if (!entry.hasKapiMode) {
        // Firmware can only keep its original 32-bit scanout until the first real modeset.
        const bool available = _usingBootConsoleFallback &&
                               _bootRange &&
                               depth == 0 &&
                               !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE);
        return available ? kIOReturnSuccess : kIOReturnUnsupported;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (!dev || _headIndex >= _adapter->numHwHeads || !_adapter->displayFlipScratch || !_displayHandle) {
        return kIOReturnNotReady;
    }

    if (_internalPanel && !NVRMOpenRegistry::nvkmsOwnsPanel(_adapter, _displayHandle)) {
        return kIOReturnNotReady;
    }
    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    if (!kapi.allocateMemory ||
        !kapi.freeMemory ||
        !kapi.createSurface ||
        !kapi.destroySurface ||
        !kapi.mapMemory ||
        !kapi.unmapMemory ||
        !kapi.applyModeSetConfig) {
        return kIOReturnUnsupported;
    }
    IODeviceMemory *newRange = nullptr;
    struct NvKmsKapiSurface *newSurf = nullptr;
    const IOReturn allocRc =
        allocAndMapScanoutSurface(_adapter, dev, entry.width, entry.height, depth, &newRange, &newSurf);
    if (allocRc != kIOReturnSuccess) {
        return allocRc;
    }

    td.dev = devRef.detach();
    bool needDisableConsole = false;
    NvBool ok = NV_FALSE;
    // The framebuffer's 30-bit red mask occupies the blue field of A2B10G10R10.
    const bool swapRb = depth == 1;

    const bool modeWantsHdr = _hdrSupported && isDynamicRangeHdr(entry.dynamicRange);
    const bool wantHdr = _hdrSupported && (_hdrEnabled || modeWantsHdr);
    const enum NvKmsInfoFrameEOTF wantEotf =
        !wantHdr ? NVKMS_INFOFRAME_EOTF_SDR_GAMMA
                 : (_hdrEnabled ? _hdrEotf
                                : ((entry.dynamicRange == kIODynamicRangeTraditionalGammaHDR)
                                       ? NVKMS_INFOFRAME_EOTF_HDR_GAMMA
                                       : NVKMS_INFOFRAME_EOTF_ST2084));
    const struct NvKmsHDRStaticMetadata wantMeta =
        _hdrEnabled ? _hdrMeta : (_hasEdidHdrMeta ? _defaultHdrMeta : NvKmsHDRStaticMetadata {});

    const bool modeWantsVrr = _vrrSupported && (entry.verticalBlankingExtension > 0U);
    const bool wantVrr = _vrrSupported && (_vrrAttrEnabled || modeWantsVrr);
    const uint32_t activeVbe = (_vrrSupported && entry.isDetailedMode) ? entry.verticalBlankingExtension : 0U;
    const enum NvKmsRotation wantRot =
        ((entry.scalerFlags & kIOScaleRotateFlags) == kIOScaleRotate180) ? NVKMS_ROTATION_180 : NVKMS_ROTATION_0;

    enum NvKmsOutputColorimetry reqColorimetry = NVKMS_OUTPUT_COLORIMETRY_DEFAULT;
    uint32_t reqColorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    uint32_t reqColorBpc = NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
    resolveLinkColorConfig(
        _adapter, _signalFormat, &entry, wantHdr, &reqColorimetry, &reqColorFormat, &reqColorBpc);

    uint64_t quiescedSeq = 0;
    bool aborted = false;
    {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        if (!_adapter->nvkmsKapiReady ||
            _adapter->nvkmsKapiDevice != dev ||
            __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            aborted = true;
        }
        if (!aborted) {
            NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
            memset(scratch, 0, sizeof(*scratch));

            // The first commit claims every head, with zero displays on all peers.
            scratch->cfg.headsMask =
                _adapter->firstModesetCommitted ? (1U << _headIndex) : (1U << _adapter->numHwHeads) - 1U;

            NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
            struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
            // KmsSetMode unconditionally loads every layer's CSC11 matrix; identity prevents black scanout.
            initHeadLayerCscDefaults(hc, nullptr);
            hc.modeSetConfig.bActive = NV_TRUE;
            hc.modeSetConfig.numDisplays = 1;
            hc.modeSetConfig.displays[0] = _displayHandle;
            hc.modeSetConfig.mode = entry.kapiMode;
            hc.modeSetConfig.vrrEnabled = wantVrr ? NV_TRUE : NV_FALSE;
            hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
            hc.modeSetConfig.colorFormat = reqColorFormat;
            hc.modeSetConfig.colorBpc = reqColorBpc;
            hc.modeSetConfig.colorimetry = reqColorimetry;
            hc.modeSetConfig.hdrInfoFrame.enabled = wantHdr ? NV_TRUE : NV_FALSE;
            hc.modeSetConfig.hdrInfoFrame.eotf = wantEotf;
            hc.modeSetConfig.hdrInfoFrame.staticMetadata = wantMeta;
            hc.flags.activeChanged = NV_TRUE;
            hc.flags.displaysChanged = NV_TRUE;
            hc.flags.modeChanged = NV_TRUE;
            hc.flags.vrrEnabledChanged = NV_TRUE;
            hc.flags.olutFpNormScaleChanged = NV_TRUE;
            hc.flags.hdrInfoFrameChanged = NV_TRUE;
            hc.flags.colorimetryChanged = NV_TRUE;
            hc.flags.colorFormatChanged = NV_TRUE;
            hc.flags.colorBpcChanged = NV_TRUE;

            head.configureAux(hc, true);
            if (_gammaDirty) {
                auto &olut = hc.modeSetConfig.olut;
                if (!NVRMOpenRegistry::nvkmsUploadLutSurface(_adapter,
                                                             _headIndex,
                                                             true,
                                                             _gammaCache,
                                                             _gammaCache + kMaxGammaEntries,
                                                             _gammaCache + 2U * kMaxGammaEntries,
                                                             _gammaCount,
                                                             16U,
                                                             true,
                                                             &olut.lutSurface,
                                                             &olut.vssSegments,
                                                             &olut.lutEntries)) {
                    td.scanoutSurf = newSurf;
                    td.scanoutRange = newRange;
                    return kIOReturnIOError;
                }
                olut.enabled = NV_TRUE;
                hc.flags.olutChanged = NV_TRUE;
            }

            struct NvKmsKapiLayerRequestedConfig &primary = hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
            primary.config.surface = newSurf;
            primary.config.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
            primary.config.rrParams.rotation = wantRot;
            primary.config.minPresentInterval = 1;
            primary.config.srcX = 0;
            primary.config.srcY = 0;
            primary.config.srcWidth = static_cast<NvU16>(entry.width);
            primary.config.srcHeight = static_cast<NvU16>(entry.height);
            primary.config.dstX = 0;
            primary.config.dstY = 0;
            const uint32_t wireW =
                (entry.kapiMode.timings.hVisible > 0U) ? entry.kapiMode.timings.hVisible : entry.width;
            const uint32_t wireH =
                (entry.kapiMode.timings.vVisible > 0U) ? entry.kapiMode.timings.vVisible : entry.height;
            primary.config.dstWidth = static_cast<NvU16>(wireW);
            primary.config.dstHeight = static_cast<NvU16>(wireH);
            writeIdentityCscMatrix(&primary.config.csc);
            primary.config.cscUseMain = NV_FALSE;
            primary.flags.surfaceChanged = NV_TRUE;
            primary.flags.srcXYChanged = NV_TRUE;
            primary.flags.srcWHChanged = NV_TRUE;
            primary.flags.dstXYChanged = NV_TRUE;
            primary.flags.dstWHChanged = NV_TRUE;
            primary.flags.cscChanged = NV_TRUE;
            if (swapRb) {
                writeSwapRbCscMatrix(&primary.config.matrixOverrides.fmtCtm);
                primary.config.matrixOverrides.enabled.fmtCtm = NV_TRUE;
            } else {
                primary.config.matrixOverrides.enabled.fmtCtm = NV_FALSE;
            }
            primary.flags.matrixOverridesChanged = NV_TRUE;
            if (depth == 2) {
                primary.config.inputTf = NVKMS_INPUT_TF_LINEAR;
                primary.config.ilut.enabled = NV_FALSE;
                primary.flags.inputTfChanged = NV_TRUE;
                primary.flags.ilutChanged = NV_TRUE;
            }

            ok = kapi.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE) &&
                 scratch->reply.flipResult == NV_KMS_FLIP_RESULT_SUCCESS;
            if (!ok && hc.modeSetConfig.colorFormat != NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN) {
                hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
                memset(&scratch->reply, 0, sizeof(scratch->reply));
                ok = kapi.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE) &&
                     scratch->reply.flipResult == NV_KMS_FLIP_RESULT_SUCCESS;
            }
            if (!ok && hc.modeSetConfig.colorBpc != NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN) {
                hc.modeSetConfig.colorBpc = NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
                memset(&scratch->reply, 0, sizeof(scratch->reply));
                ok = kapi.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE) &&
                     scratch->reply.flipResult == NV_KMS_FLIP_RESULT_SUCCESS;
            }
            if (ok) {
                head.acceptPresentation(hc);
                head.olutOwnedByPipe = false;
                head.lastLoggedOlutTf = 0xFFU;
                head.cursor = head.requestedCursor;
                _gammaDirty = false;
                _adapter->firstModesetCommitted = true;
                needDisableConsole = !__atomic_exchange_n(&_adapter->consoleDisabled, true, __ATOMIC_ACQ_REL);
                head.flip.quiesce();
                td.scanoutSurf = head.scanoutSurf;
                td.scanoutRange = head.scanoutRange;
                td.detachLayers(head);
                head.layerFmtSwapActive[NVKMS_KAPI_LAYER_PRIMARY_IDX] = swapRb;
                head.layerWasFp16[NVKMS_KAPI_LAYER_PRIMARY_IDX] = depth == 2;
                head.activeDisplay = _displayHandle;
                head.activeMode = entry.kapiMode;
                head.scanoutSurf = newSurf;
                head.scanoutRange = newRange;
                head.activeScanoutWidth = entry.width;
                head.activeScanoutHeight = entry.height;
                head.activeScanoutSwapRB = swapRb;
                head.vrrEnabled = wantVrr;
                head.verticalBlankingExtension = activeVbe;
                head.hdrEnabled = wantHdr;
                head.hdrEotf = wantEotf;
                head.hdrMeta = wantMeta;
                head.colorFormat = hc.modeSetConfig.colorFormat;
                head.colorBpc = hc.modeSetConfig.colorBpc;
                head.colorimetry = hc.modeSetConfig.colorimetry;
                head.layerRotation = wantRot;
                head.modeActive = true;
                head.dpmsOff = false;
                quiescedSeq = head.flip.submitted;
            }
        }
    }

    if (!ok) {
        NVRM_DBG("head[%u]: modeset %ux%u depth=%d %s",
                 _headIndex,
                 entry.width,
                 entry.height,
                 depth,
                 aborted ? "ABORTED" : "FAILED");
        td.scanoutSurf = newSurf;
        td.scanoutRange = newRange;
        return aborted ? kIOReturnNotReady : kIOReturnIOError;
    }
    td.notify = true;
    td.sequence = quiescedSeq;

    if (needDisableConsole && kapi.framebufferConsoleDisabled != nullptr) {
        kapi.framebufferConsoleDisabled(dev);
    }

    _modeVrrActive = modeWantsVrr;
    _activeVbe = activeVbe;
    _activeVrrMaxStretch = entry.vrrMaxStretch;
    _activeVrrMaxShrink = entry.vrrMaxShrink;
    _modeHdrActive = modeWantsHdr;
    _activeColorimetry = (entry.colorimetry != 0U) ? entry.colorimetry
                                                   : (wantHdr ? kIOColorimetryBT2100 : kIOColorimetryNativeRGB);
    _activeDynamicRange = wantHdr ? ((entry.dynamicRange != 0U) ? entry.dynamicRange : kIODynamicRangeHDR10)
                                  : ((entry.dynamicRange != 0U) ? entry.dynamicRange : kIODynamicRangeSDR);
    _dpmsOff = false;
    (void)syncRmVblankRoutingLocked();
    refreshLinkColor();
    restorePanelLevelLocked();
    return kIOReturnSuccess;
}

void NVDADisplayFramebuffer::restorePanelLevelLocked() {
    if (!_hasBacklight) {
        return;
    }
    _restorePending =
        !NVRMOpenRegistry::nvkmsSetBacklight(_adapter, _displayHandle, panelPercent(_brightness, _panelPower), true);
    if (_restorePending) {
        NVRM_LOG("head[%u]: panel brightness restore failed", _headIndex);
    }
}

void NVDADisplayFramebuffer::refreshLinkColor() {
    int64_t format = 0;
    if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(
            _adapter, _displayHandle, NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT, &format)) {
        switch (format) {
        case NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT_RGB:
            _pixelEncoding = kIOPixelEncodingRGB444;
            break;
        case NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT_YCbCr422:
            _pixelEncoding = kIOPixelEncodingYCbCr422;
            break;
        case NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT_YCbCr444:
            _pixelEncoding = kIOPixelEncodingYCbCr444;
            break;
        case NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_FORMAT_YCbCr420:
            _pixelEncoding = kIOPixelEncodingYCbCr420;
            break;
        }
    }
    int64_t bpcVal = 0;
    if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(
            _adapter, _displayHandle, NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC, &bpcVal) &&
        (bpcVal == 6 || bpcVal == 8 || bpcVal == 10 || bpcVal == 12)) {
        _colorBpc = static_cast<uint32_t>(bpcVal);
    }
}

IOReturn NVDADisplayFramebuffer::applyNvkmsDpms(bool dpmsOff, NVHeadTeardownHandles &td) {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        _adapter->displayFlipScratch == nullptr ||
        _adapter->nvkmsKapiTable.applyModeSetConfig == nullptr) {
        return kIOReturnSuccess;
    }
    if (!_connected || _displayHandle == 0) {
        return kIOReturnSuccess;
    }
    if (!dpmsOff) {
        bool alreadyActive = false;
        {
            NVScopedLock flipGuard(_adapter->displayFlipLock);
            const NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
            alreadyActive = head.modeActive && !head.dpmsOff && head.activeDisplay == _displayHandle;
        }
        if (alreadyActive) {
            if (_hasBacklight && (_dpmsOff || _restorePending)) {
                NVNvkmsDeviceRef dev(_adapter);
                if (dev.get()) {
                    restorePanelLevelLocked();
                } else {
                    _restorePending = true;
                }
            }
            _dpmsOff = false;
            return kIOReturnSuccess;
        }
        const NVDisplayModeEntry *cur = findModeLocked(_currentModeId);
        if (cur != nullptr) {
            return applyNvkmsMode(*cur, _currentDepth, td);
        }
        return kIOReturnSuccess;
    }

    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnSuccess;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice != dev ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnSuccess;
    }
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    if (!head.modeActive || head.dpmsOff) {
        _dpmsOff = true;
        return kIOReturnSuccess;
    }
    NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
    memset(scratch, 0, sizeof(*scratch));
    scratch->cfg.headsMask = (1U << _headIndex);
    struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
    initHeadLayerCscDefaults(hc, &head);
    hc.modeSetConfig.bActive = NV_FALSE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.activeDisplay;
    hc.modeSetConfig.mode = head.activeMode;
    hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    hc.flags.activeChanged = NV_TRUE;
    if (!_adapter->nvkmsKapiTable.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE) ||
        scratch->reply.flipResult != NV_KMS_FLIP_RESULT_SUCCESS) {
        return kIOReturnIOError;
    }
    head.flip.quiesce();
    td.detachLayers(head);
    td.sequence = head.flip.submitted;
    td.notify = true;
    td.dev = devRef.detach();
    head.dpmsOff = true;
    _dpmsOff = true;
    flipGuard.unlock();
    (void)syncRmVblankRoutingLocked();
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::commitOlutUpdate() {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        _adapter->displayFlipScratch == nullptr ||
        _adapter->nvkmsKapiTable.applyModeSetConfig == nullptr) {
        return kIOReturnSuccess;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnSuccess;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice != dev ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnSuccess;
    }
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    if (!head.modeActive || head.dpmsOff || head.activeDisplay == 0) {
        return kIOReturnSuccess;
    }
    if (head.readerOwner != nullptr && head.olutOwnedByPipe) {
        // CoreDisplay resets legacy FB gamma to identity after taking ownership of the DisplayPipe OLUT
        // (e.g. PQ OETF / calibration). Preserve the DisplayPipe's active OLUT while it owns the head.
        _gammaDirty = false;
        return kIOReturnSuccess;
    }
    _gammaDirty = false;
    decltype(head.pendingOlut) lut {};
    const uint16_t *r = _gammaCache;
    const uint16_t *g = _gammaCache + kMaxGammaEntries;
    const uint16_t *b = _gammaCache + 2U * kMaxGammaEntries;
    if (!NVRMOpenRegistry::nvkmsUploadLutSurface(_adapter,
                                                 _headIndex,
                                                 true,
                                                 r,
                                                 g,
                                                 b,
                                                 _gammaCount,
                                                 16U,
                                                 true,
                                                 &lut.lutSurface,
                                                 &lut.vssSegments,
                                                 &lut.lutEntries)) {
        return kIOReturnUnsupported;
    }
    lut.enabled = NV_TRUE;
    head.pendingOlut = lut;
    return NVRMOpenRegistry::nvkmsCommitAuxLocked(_adapter, _headIndex, dev);
}

IOReturn NVDADisplayFramebuffer::commitHdrUpdate(bool enabled,
                                                 NvKmsInfoFrameEOTF eotf,
                                                 const NvKmsHDRStaticMetadata &metadata,
                                                 NVHeadTeardownHandles &td) {
    if (enabled && !_hdrSupported) {
        return kIOReturnUnsupported;
    }
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        _adapter->displayFlipScratch == nullptr ||
        _adapter->nvkmsKapiTable.applyModeSetConfig == nullptr) {
        return kIOReturnSuccess;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnSuccess;
    }

    const NVDisplayModeEntry *curMode = findModeLocked(_currentModeId);
    enum NvKmsOutputColorimetry desiredColorimetry = NVKMS_OUTPUT_COLORIMETRY_DEFAULT;
    uint32_t desiredFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    uint32_t desiredBpc = NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
    resolveLinkColorConfig(
        _adapter, _signalFormat, curMode, enabled, &desiredColorimetry, &desiredFormat, &desiredBpc);

    NVScopedLock flipGuard(_adapter->displayFlipLock);
    for (uint32_t waitMs = 0U; waitMs < 50U; ++waitMs) {
        if (!_adapter->nvkmsKapiReady ||
            _adapter->nvkmsKapiDevice != dev ||
            __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            return kIOReturnSuccess;
        }
        NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
        if (!head.modeActive || head.dpmsOff || head.activeDisplay == 0) {
            return kIOReturnSuccess;
        }
        if (!head.flip.busy()) {
            break;
        }
        flipGuard.unlock();
        IOSleep(1);
        flipGuard.lock();
    }

    if (!_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice != dev ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnSuccess;
    }
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    if (!head.modeActive || head.dpmsOff || head.activeDisplay == 0) {
        return kIOReturnSuccess;
    }
    if (head.flip.busy()) {
        return kIOReturnBusy;
    }

    const bool bpcChanged = (desiredBpc != head.colorBpc);
    const bool fmtChanged = (desiredFormat != head.colorFormat);
    if (head.hdrEnabled == enabled &&
        head.hdrEotf == eotf &&
        head.colorimetry == desiredColorimetry &&
        !bpcChanged &&
        !fmtChanged &&
        memcmp(&head.hdrMeta, &metadata, sizeof(metadata)) == 0) {
        _activeColorimetry = enabled ? kIOColorimetryBT2100 : kIOColorimetryNativeRGB;
        _activeDynamicRange = enabled ? kIODynamicRangeHDR10 : kIODynamicRangeSDR;
        return kIOReturnSuccess;
    }
    if (head.scanoutSurf == nullptr) {
        return kIOReturnNotReady;
    }

    // Force a deterministic KmsSetMode path (modeChanged = NV_TRUE) with the framebuffer's own
    // scanoutSurf and full layer detach/quiesce so flip tracking and overlay layers stay in sync
    // across both flip-synchronized and non-flip-synchronized EVO generations.
    NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
    memset(scratch, 0, sizeof(*scratch));
    scratch->cfg.headsMask = (1U << _headIndex);
    struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
    initHeadLayerCscDefaults(hc, &head);
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.activeDisplay;
    hc.modeSetConfig.mode = head.activeMode;
    hc.modeSetConfig.vrrEnabled = head.vrrEnabled ? NV_TRUE : NV_FALSE;
    hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
    hc.modeSetConfig.colorFormat = desiredFormat;
    hc.modeSetConfig.colorBpc = desiredBpc;
    hc.modeSetConfig.hdrInfoFrame.enabled = enabled ? NV_TRUE : NV_FALSE;
    hc.modeSetConfig.hdrInfoFrame.eotf = eotf;
    hc.modeSetConfig.hdrInfoFrame.staticMetadata = metadata;
    hc.modeSetConfig.colorimetry = desiredColorimetry;
    hc.flags.modeChanged = NV_TRUE;
    hc.flags.hdrInfoFrameChanged = NV_TRUE;
    hc.flags.colorimetryChanged = NV_TRUE;
    hc.flags.colorFormatChanged = fmtChanged ? NV_TRUE : NV_FALSE;
    hc.flags.colorBpcChanged = bpcChanged ? NV_TRUE : NV_FALSE;
    hc.flags.olutFpNormScaleChanged = NV_TRUE;

    head.configureAux(hc, true);

    const uint32_t pIdx = NVKMS_KAPI_LAYER_PRIMARY_IDX;
    struct NvKmsKapiLayerRequestedConfig &primary = hc.layerRequestedConfig[pIdx];
    primary.config.surface = head.scanoutSurf;
    primary.config.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
    primary.config.rrParams.rotation = head.layerRotation;
    primary.config.minPresentInterval = 1U;
    const uint32_t srcW = (head.activeScanoutWidth > 0U) ? head.activeScanoutWidth : head.activeMode.timings.hVisible;
    const uint32_t srcH = (head.activeScanoutHeight > 0U) ? head.activeScanoutHeight : head.activeMode.timings.vVisible;
    const uint32_t dstW = (head.activeMode.timings.hVisible > 0U) ? head.activeMode.timings.hVisible : srcW;
    const uint32_t dstH = (head.activeMode.timings.vVisible > 0U) ? head.activeMode.timings.vVisible : srcH;
    primary.config.srcX = 0U;
    primary.config.srcY = 0U;
    primary.config.srcWidth = static_cast<NvU16>(srcW);
    primary.config.srcHeight = static_cast<NvU16>(srcH);
    primary.config.dstX = 0;
    primary.config.dstY = 0;
    primary.config.dstWidth = static_cast<NvU16>(dstW);
    primary.config.dstHeight = static_cast<NvU16>(dstH);
    writeIdentityCscMatrix(&primary.config.csc);
    primary.config.cscUseMain = NV_FALSE;
    primary.flags.surfaceChanged = NV_TRUE;
    primary.flags.srcXYChanged = NV_TRUE;
    primary.flags.srcWHChanged = NV_TRUE;
    primary.flags.dstXYChanged = NV_TRUE;
    primary.flags.dstWHChanged = NV_TRUE;
    primary.flags.cscChanged = NV_TRUE;
    if (head.activeScanoutSwapRB) {
        writeSwapRbCscMatrix(&primary.config.matrixOverrides.fmtCtm);
        primary.config.matrixOverrides.enabled.fmtCtm = NV_TRUE;
    } else {
        primary.config.matrixOverrides.enabled.fmtCtm = NV_FALSE;
    }
    primary.flags.matrixOverridesChanged = NV_TRUE;
    if (_currentDepth == 2) {
        primary.config.inputTf = NVKMS_INPUT_TF_LINEAR;
        primary.config.ilut.enabled = NV_FALSE;
        primary.flags.inputTfChanged = NV_TRUE;
        primary.flags.ilutChanged = NV_TRUE;
    }

    NvBool ok = _adapter->nvkmsKapiTable.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE) &&
                scratch->reply.flipResult == NV_KMS_FLIP_RESULT_SUCCESS;
    if (!ok && hc.modeSetConfig.colorFormat != NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN) {
        hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
        hc.flags.colorFormatChanged = NV_TRUE;
        memset(&scratch->reply, 0, sizeof(scratch->reply));
        ok = _adapter->nvkmsKapiTable.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE) &&
             scratch->reply.flipResult == NV_KMS_FLIP_RESULT_SUCCESS;
    }
    if (!ok && hc.modeSetConfig.colorBpc != NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN) {
        hc.modeSetConfig.colorBpc = NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
        hc.flags.colorBpcChanged = NV_TRUE;
        memset(&scratch->reply, 0, sizeof(scratch->reply));
        ok = _adapter->nvkmsKapiTable.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE) &&
             scratch->reply.flipResult == NV_KMS_FLIP_RESULT_SUCCESS;
    }
    if (ok) {
        head.acceptPresentation(hc);
        head.olutOwnedByPipe = false;
        head.lastLoggedOlutTf = 0xFFU;
        head.cursor = head.requestedCursor;
        head.flip.quiesce();
        td.dev = devRef.detach();
        td.detachLayers(head);
        head.layerFmtSwapActive[pIdx] = head.activeScanoutSwapRB;
        head.layerWasFp16[pIdx] = (_currentDepth == 2);
        head.hdrEnabled = enabled;
        head.hdrEotf = eotf;
        head.hdrMeta = metadata;
        head.colorFormat = hc.modeSetConfig.colorFormat;
        head.colorBpc = hc.modeSetConfig.colorBpc;
        head.colorimetry = hc.modeSetConfig.colorimetry;
        td.notify = true;
        td.sequence = head.flip.submitted;
        _activeColorimetry = enabled ? kIOColorimetryBT2100 : kIOColorimetryNativeRGB;
        _activeDynamicRange = enabled ? kIODynamicRangeHDR10 : kIODynamicRangeSDR;
        flipGuard.unlock();
        (void)syncRmVblankRoutingLocked();
        refreshLinkColor();
        return kIOReturnSuccess;
    }
    return kIOReturnIOError;
}

void NVDADisplayFramebuffer::publishControllerProperties() {
    bool connected = false;
    bool vrrSupported = false;
    bool hdrSupported = false;
    NvKmsConnectorSignalFormat sigFmt = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
    NvKmsConnectorType connType = NVKMS_CONNECTOR_TYPE_UNKNOWN;
    uint32_t dpyMaxPclkKHz = 0U;
    if (_fbLock != nullptr) {
        NVScopedLock fbGuard(_fbLock);
        connected = _connected;
        vrrSupported = _vrrSupported;
        hdrSupported = _hdrSupported;
        sigFmt = _signalFormat;
        connType = _connectorType;
        dpyMaxPclkKHz = _maxPixelClockKHz;
    }

    const uint32_t olutEntries = (_adapter != nullptr &&
                                  _adapter->nvkmsResInfo != nullptr &&
                                  _adapter->nvkmsResInfo->lutCaps.olut.supported &&
                                  _adapter->nvkmsResInfo->lutCaps.olut.lutEntries > 0U &&
                                  _adapter->nvkmsResInfo->lutCaps.olut.lutEntries <= kMaxGammaEntries)
                                     ? _adapter->nvkmsResInfo->lutCaps.olut.lutEntries
                                     : 256U;
    setProperty("IOFBGammaHeaderSize", 0ULL, 32);
    setProperty(kIOFBGammaWidthKey, 16ULL, 32);
    setProperty(kIOFBGammaCountKey, static_cast<uint64_t>(olutEntries), 32);
    // Bit 10 (kIOFBSetTransform) enables 90/180/270 display rotation in macOS System Settings.
    setProperty(kIOFBProbeOptionsKey, static_cast<uint64_t>(kNVFBSetTransformOption), 32);

    uint32_t avSignalType = kIOFBAVSignalTypeUnknown;
    if (sigFmt == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP) {
        avSignalType = kIOFBAVSignalTypeDP;
    } else if (sigFmt == NVKMS_CONNECTOR_SIGNAL_FORMAT_TMDS) {
        avSignalType = (connType == NVKMS_CONNECTOR_TYPE_DVI_I || connType == NVKMS_CONNECTOR_TYPE_DVI_D)
                           ? kIOFBAVSignalTypeDVI
                           : kIOFBAVSignalTypeHDMI;
    } else if (sigFmt == NVKMS_CONNECTOR_SIGNAL_FORMAT_VGA) {
        avSignalType = kIOFBAVSignalTypeVGA;
    }
    setProperty(kIOFBAVSignalTypeKey, static_cast<uint64_t>(avSignalType), 32);

    const uint32_t maxW =
        (_adapter != nullptr && _adapter->nvkmsResInfo != nullptr && _adapter->nvkmsResInfo->caps.maxWidthInPixels > 0U)
            ? _adapter->nvkmsResInfo->caps.maxWidthInPixels
            : 7680U;
    const uint32_t maxH = (_adapter != nullptr &&
                           _adapter->nvkmsResInfo != nullptr &&
                           _adapter->nvkmsResInfo->caps.maxHeightInPixels > 0U)
                              ? _adapter->nvkmsResInfo->caps.maxHeightInPixels
                              : 4320U;
    uint64_t maxPixelClockHz = 2500000000ULL;
    if (dpyMaxPclkKHz > 0U && static_cast<uint64_t>(dpyMaxPclkKHz) * 1000ULL > maxPixelClockHz) {
        maxPixelClockHz = static_cast<uint64_t>(dpyMaxPclkKHz) * 1000ULL;
    }
    const bool advertiseHdr = !connected || hdrSupported;

    auto *range = static_cast<IODisplayTimingRange *>(IOMallocZero(sizeof(IODisplayTimingRange)));
    if (range != nullptr) {
        range->version = kIOTimingRangeV1;
        range->minPixelClock = 40000ULL;
        range->maxPixelClock = maxPixelClockHz;
        range->maxPixelError = 1000000U;
        range->supportedSyncFlags = kIORangeSupportsSeparateSyncs | (vrrSupported ? kNVRangeSupportsVRR : 0U);
        range->supportedSignalLevels = 0;
        range->supportedSignalConfigs = kIORangeSupportsInterlacedCEATiming;
        range->minFrameRate = 10U;
        range->maxFrameRate = 500U;
        range->minLineRate = 10000U;
        range->maxLineRate = 1000000U;
        range->maxHorizontalTotal = maxW + 4096U;
        range->maxVerticalTotal = maxH + kNVMaxVrrVerticalBlanking;
        range->charSizeHorizontalActive = 1U;
        range->charSizeHorizontalBlanking = 1U;
        range->charSizeHorizontalSyncOffset = 1U;
        range->charSizeHorizontalSyncPulse = 1U;
        range->charSizeVerticalActive = 1U;
        range->charSizeVerticalBlanking = 1U;
        range->charSizeVerticalSyncOffset = 1U;
        range->charSizeVerticalSyncPulse = 1U;
        range->charSizeHorizontalBorderLeft = 1U;
        range->charSizeHorizontalBorderRight = 1U;
        range->charSizeVerticalBorderTop = 1U;
        range->charSizeVerticalBorderBottom = 1U;
        range->charSizeHorizontalTotal = 1U;
        range->charSizeVerticalTotal = 1U;
        range->minHorizontalActiveClocks = 320U;
        range->maxHorizontalActiveClocks = maxW;
        range->minHorizontalBlankingClocks = 8U;
        range->maxHorizontalBlankingClocks = 4096U;
        range->minHorizontalSyncOffsetClocks = 1U;
        range->maxHorizontalSyncOffsetClocks = 1024U;
        range->minHorizontalPulseWidthClocks = 1U;
        range->maxHorizontalPulseWidthClocks = 1024U;
        range->minVerticalActiveClocks = 200U;
        range->maxVerticalActiveClocks = maxH;
        range->minVerticalBlankingClocks = 1U;
        range->maxVerticalBlankingClocks = kNVMaxVrrVerticalBlanking;
        range->minVerticalSyncOffsetClocks = 1U;
        range->maxVerticalSyncOffsetClocks = 256U;
        range->minVerticalPulseWidthClocks = 1U;
        range->maxVerticalPulseWidthClocks = 256U;
        // CoreDisplay's CheckTimingWithRange skips maxNumLinks only for "NVDA"-named FBs;
        // for AMD/Intel FBs, any mode >165 MHz has numLinks >= 2 and fails with error 0x23 if maxNumLinks == 1.
        range->maxNumLinks = 4U;
        range->minLink0PixelClock = static_cast<UInt32>(range->minPixelClock / 1000ULL);
        range->maxLink0PixelClock = static_cast<UInt32>(range->maxPixelClock / 1000ULL);
        range->minLink1PixelClock = range->minLink0PixelClock;
        range->maxLink1PixelClock = range->maxLink0PixelClock;
        range->supportedPixelEncoding = kIORangePixelEncodingRGB444 |
                                        kIORangePixelEncodingYCbCr444 |
                                        kIORangePixelEncodingYCbCr422 |
                                        kIORangePixelEncodingYCbCr420;
        range->supportedBitsPerColorComponent =
            kIORangeBitsPerColorComponent8 | kIORangeBitsPerColorComponent10 | kIORangeBitsPerColorComponent12;
        range->supportedColorimetryModes = kIORangeColorimetryNativeRGB |
                                           kIORangeColorimetrysRGB |
                                           kIORangeColorimetryDCIP3 |
                                           kIORangeColorimetryBT601 |
                                           kIORangeColorimetryBT709 |
                                           kIORangeColorimetryBT2020 |
                                           (advertiseHdr ? kIORangeColorimetryBT2100 : 0U);
        range->supportedDynamicRangeModes =
            kIORangeDynamicRangeSDR | kNVRangeDynamicRangeTraditionalGammaSDR |
            (advertiseHdr ? (kIORangeDynamicRangeHDR10 | kIORangeDynamicRangeTraditionalGammaHDR) : 0U);
        if (OSData *data = OSData::withBytes(range, sizeof(IODisplayTimingRange))) {
            setProperty(kIOFBTimingRangeKey, data);
            data->release();
        }
        IOFree(range, sizeof(IODisplayTimingRange));
    }

    IODisplayScalerInformation scaler {};
    scaler.scalerFeatures = kIOScaleCanUpSamplePixels | kIOScaleCanDownSamplePixels | kIOScaleCanSupportInset;
    scaler.maxHorizontalPixels = maxW;
    scaler.maxVerticalPixels = maxH;
    if (OSData *scalerData = OSData::withBytes(&scaler, sizeof(scaler))) {
        setProperty(kIOFBScalerInfoKey, scalerData);
        scalerData->release();
    }

    // Publish IOFBI2CInterfaceInfo before IOFramebuffer::open() instantiates IOFramebufferI2CInterface.
    if (OSArray *busArray = OSArray::withCapacity(1)) {
        if (OSDictionary *busDict = OSDictionary::withCapacity(4)) {
            const uint32_t busType =
                (sigFmt == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP) ? kIOI2CBusTypeDisplayPort : kIOI2CBusTypeI2C;
            const uint32_t supportedTypes = (1U << kIOI2CNoTransactionType) |
                                            (1U << kIOI2CSimpleTransactionType) |
                                            (1U << kIOI2CDDCciReplyTransactionType) |
                                            (1U << kIOI2CCombinedTransactionType) |
                                            (1U << kIOI2CDisplayPortNativeTransactionType);
            if (OSNumber *nId = OSNumber::withNumber(0ULL, 32)) {
                busDict->setObject(kIOI2CInterfaceIDKey, nId);
                nId->release();
            }
            if (OSNumber *nType = OSNumber::withNumber(static_cast<uint64_t>(busType), 32)) {
                busDict->setObject(kIOI2CBusTypeKey, nType);
                nType->release();
            }
            if (OSNumber *nTx = OSNumber::withNumber(static_cast<uint64_t>(supportedTypes), 32)) {
                busDict->setObject(kIOI2CTransactionTypesKey, nTx);
                nTx->release();
            }
            if (OSNumber *nFlags = OSNumber::withNumber(static_cast<uint64_t>(kIOI2CUseSubAddressCommFlag), 32)) {
                busDict->setObject(kIOI2CSupportedCommFlagsKey, nFlags);
                nFlags->release();
            }
            busArray->setObject(busDict);
            busDict->release();
        }
        setProperty(kIOFBI2CInterfaceInfoKey, busArray);
        busArray->release();
    }
}

IOReturn NVDADisplayFramebuffer::enableController() {
    publishControllerProperties();
    if (!_pmRegistered) {
        _pmRegistered = true;
        registerPowerDriver(this, kNVFBPowerStates, 3);
        temporaryPowerClampOn();
        changePowerStateTo(1);
        if (IOService *prov = getProvider()) {
            prov->setProperty("IOPMIsPowerManaged", kOSBooleanTrue);
        }
    }
    NVHeadTeardownHandles td {};
    NVScopedLock fbGuard(_fbLock);
    const NVDisplayModeEntry *cur = findModeLocked(_currentModeId);
    const IOReturn rc = _connected && cur ? applyNvkmsMode(*cur, _currentDepth, td) : kIOReturnSuccess;
    fbGuard.unlock();
    releaseHeadTeardownHandles(td);
    return rc;
}

bool NVDADisplayFramebuffer::isConsoleDevice() {
    NVScopedLock fbGuard(_fbLock);
    return _ownsBootConsole;
}

IODeviceMemory *NVDADisplayFramebuffer::getApertureRange(IOPixelAperture aperture) {
    NVScopedLock fbGuard(_fbLock);
    if (aperture != kIOFBSystemAperture || (_wsaaState & kIOWSAA_StateMask) == kIOWSAA_Accelerated) {
        return nullptr;
    }
    return copyScanoutRangeLocked();
}

IODeviceMemory *NVDADisplayFramebuffer::copyScanoutRangeLocked() {
    if (_currentModeId == kOfflineModeId || !_adapter) {
        return nullptr;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (_usingBootConsoleFallback &&
        _bootRange &&
        !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE) &&
        _currentDepth == 0) {
        _bootRange->retain();
        return _bootRange;
    }
    if (!_connected || _usingBootConsoleFallback || _headIndex >= _adapter->numHwHeads) {
        return nullptr;
    }
    const auto &head = _adapter->heads[_headIndex];
    const auto *mode = findModeLocked(_currentModeId);
    if (!head.modeActive ||
        !head.scanoutRange ||
        head.activeDisplay != _displayHandle ||
        !mode ||
        head.activeScanoutWidth != mode->width ||
        head.activeScanoutHeight != mode->height ||
        head.scanoutRange->getLength() !=
            static_cast<uint64_t>(alignPitch256(mode->width, _currentDepth == 2 ? 8U : 4U)) * mode->height) {
        return nullptr;
    }
    head.scanoutRange->retain();
    return head.scanoutRange;
}

IODeviceMemory *NVDADisplayFramebuffer::getVRAMRange() {
    NVScopedLock fbGuard(_fbLock);
    // Only the offline accelerator match uses a placeholder. Active VRAM and aperture share the same base.
    if (_currentModeId == kOfflineModeId && !_connected && !_usingBootConsoleFallback && _offlineRange) {
        _offlineRange->retain();
        return _offlineRange;
    }
    return copyScanoutRangeLocked();
}

const char *NVDADisplayFramebuffer::getPixelFormats() { return kNVPixelFormats; }

IOItemCount NVDADisplayFramebuffer::getDisplayModeCount() {
    NVScopedLock fbGuard(_fbLock);
    return (_modeCount > 0) ? static_cast<IOItemCount>(_modeCount) : 1;
}

IOReturn NVDADisplayFramebuffer::getDisplayModes(IODisplayModeID *allDisplayModes) {
    if (!allDisplayModes) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (_modeCount == 0) {
        allDisplayModes[0] = kOfflineModeId;
    } else {
        for (uint32_t i = 0; i < _modeCount; ++i) {
            allDisplayModes[i] = _modes[i].modeId;
        }
    }
    return kIOReturnSuccess;
}

static void describeDisplayMode(const NVDisplayModeEntry &mode, IODisplayModeInformation *info) {
    memset(info, 0, sizeof(*info));
    info->nominalWidth = mode.width;
    info->nominalHeight = mode.height;
    info->refreshRate = mode.refreshHz16_16;
    info->maxDepthIndex = mode.hasKapiMode ? 2 : 0;
    uint32_t flags = kDisplayModeValidFlag | kDisplayModeSafeFlag;
    if (mode.preferred) {
        flags |= kDisplayModeDefaultFlag | kDisplayModeNativeFlag;
    }
    if (mode.interlaced || (mode.hasKapiMode && mode.kapiMode.timings.flags.interlaced)) {
        flags |= kDisplayModeInterlacedFlag;
    }
    info->flags = flags;
    if (mode.hasKapiMode) {
        info->imageWidth = static_cast<UInt16>(mode.kapiMode.timings.widthMM);
        info->imageHeight = static_cast<UInt16>(mode.kapiMode.timings.heightMM);
    }
}

IOReturn NVDADisplayFramebuffer::getInformationForDisplayMode(IODisplayModeID displayMode,
                                                              IODisplayModeInformation *info) {
    if (!info || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (displayMode == kOfflineModeId) {
        memset(info, 0, sizeof(*info));
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (!m) {
        return kIOReturnBadArgument;
    }
    describeDisplayMode(*m, info);
    return kIOReturnSuccess;
}

UInt64 NVDADisplayFramebuffer::getPixelFormatsForDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    (void)displayMode;
    (void)depth;
    return 0;
}

IOReturn NVDADisplayFramebuffer::getPixelInformation(IODisplayModeID displayMode,
                                                     IOIndex depth,
                                                     IOPixelAperture aperture,
                                                     IOPixelInformation *pixelInfo) {
    if (!pixelInfo || depth < 0 || depth > 2 || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    if (aperture != kIOFBSystemAperture) {
        return kIOReturnUnsupportedMode;
    }
    NVScopedLock fbGuard(_fbLock);
    memset(pixelInfo, 0, sizeof(*pixelInfo));
    uint32_t bppBytes = 4U;
    if (depth == 0) {
        pixelInfo->bitsPerPixel = 32;
        pixelInfo->pixelType = kIORGBDirectPixels;
        pixelInfo->componentCount = 3;
        pixelInfo->bitsPerComponent = 8;
        pixelInfo->componentMasks[0] = 0x00FF0000;
        pixelInfo->componentMasks[1] = 0x0000FF00;
        pixelInfo->componentMasks[2] = 0x000000FF;
        strlcpy(pixelInfo->pixelFormat, IO32BitDirectPixels, sizeof(pixelInfo->pixelFormat));
    } else if (depth == 1) {
        pixelInfo->bitsPerPixel = 32;
        pixelInfo->pixelType = kIORGBDirectPixels;
        pixelInfo->componentCount = 3;
        pixelInfo->bitsPerComponent = 10;
        pixelInfo->componentMasks[0] = 0x3FF00000;
        pixelInfo->componentMasks[1] = 0x000FFC00;
        pixelInfo->componentMasks[2] = 0x000003FF;
        strlcpy(pixelInfo->pixelFormat, kIO30BitDirectPixels, sizeof(pixelInfo->pixelFormat));
    } else {
        bppBytes = 8U;
        pixelInfo->bitsPerPixel = 64;
        pixelInfo->pixelType = 6; // kIORGBSignedFloatingPointPixels
        pixelInfo->componentCount = 3;
        pixelInfo->bitsPerComponent = 16;
        pixelInfo->componentMasks[0] = 0x0000FFFF;
        pixelInfo->componentMasks[3] = 0xFFFF0000;
        pixelInfo->componentMasks[5] = 0x0000FFFF;
        strlcpy(pixelInfo->pixelFormat, "-16FR16FG16FB16", sizeof(pixelInfo->pixelFormat));
    }

    if (displayMode == kOfflineModeId) {
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (!m) {
        return kIOReturnBadArgument;
    }
    if (!m->hasKapiMode && depth != 0) {
        return kIOReturnUnsupported;
    }
    pixelInfo->bytesPerRow = (depth == 0) ? m->strideBytes : alignPitch256(m->width, bppBytes);
    pixelInfo->activeWidth = m->width;
    pixelInfo->activeHeight = m->height;
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::getCurrentDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) {
    NVScopedLock fbGuard(_fbLock);
    if (displayMode) {
        *displayMode = _currentModeId;
    }
    if (depth) {
        *depth = _currentDepth;
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::setDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    if (depth < 0 || depth > 2 || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    if (displayMode == kOfflineModeId) {
        NVHeadTeardownHandles td {};
        {
            NVScopedLock fbGuard(_fbLock);
            bool headActive = false;
            if (_adapter != nullptr && _headIndex < NVKMS_KAPI_MAX_HEADS) {
                NVScopedLock flipGuard(_adapter->displayFlipLock);
                headActive = _adapter->heads[_headIndex].modeActive;
            }
            if (_currentModeId == kOfflineModeId && !headActive) {
                return kIOReturnSuccess;
            }
            if (!disableNvkmsHeadLocked(td)) {
                return kIOReturnIOError;
            }
            _currentModeId = kOfflineModeId;
            _currentDepth = 0;
        }
        releaseHeadTeardownHandles(td);
        return kIOReturnSuccess;
    }
    NVScopedLock fbGuard(_fbLock);
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (!m) {
        return kIOReturnBadArgument;
    }
    bool modeMatches = false;
    if (_adapter != nullptr && _headIndex < NVKMS_KAPI_MAX_HEADS) {
        const bool wantHdr = _hdrSupported && (_hdrEnabled || isDynamicRangeHdr(m->dynamicRange));
        const bool wantVrr = _vrrSupported && (_vrrAttrEnabled || m->verticalBlankingExtension > 0U);
        const enum NvKmsRotation wantRot =
            ((m->scalerFlags & kIOScaleRotateFlags) == kIOScaleRotate180) ? NVKMS_ROTATION_180 : NVKMS_ROTATION_0;
        enum NvKmsOutputColorimetry reqCol = NVKMS_OUTPUT_COLORIMETRY_DEFAULT;
        uint32_t reqFmt = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
        uint32_t reqBpc = NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
        resolveLinkColorConfig(_adapter, _signalFormat, m, wantHdr, &reqCol, &reqFmt, &reqBpc);

        NVScopedLock flipGuard(_adapter->displayFlipLock);
        const auto &head = _adapter->heads[_headIndex];
        modeMatches = head.modeActive &&
                      !head.dpmsOff &&
                      head.activeDisplay == _displayHandle &&
                      head.activeScanoutWidth == m->width &&
                      head.activeScanoutHeight == m->height &&
                      head.hdrEnabled == wantHdr &&
                      head.vrrEnabled == wantVrr &&
                      head.colorimetry == reqCol &&
                      head.layerRotation == wantRot &&
                      (reqBpc == NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN || head.colorBpc == reqBpc) &&
                      (reqFmt == NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN || head.colorFormat == reqFmt) &&
                      !memcmp(&head.activeMode.timings, &m->kapiMode.timings, sizeof(head.activeMode.timings));
    }
    if (displayMode == _currentModeId && depth == _currentDepth && !_dpmsOff && modeMatches) {
        return kIOReturnSuccess;
    }
    const bool prevHdr = _hdrEnabled || _modeHdrActive;
    NVHeadTeardownHandles td {};
    const IOReturn rc = applyNvkmsMode(*m, depth, td);
    if (rc == kIOReturnSuccess) {
        _currentModeId = displayMode;
        _currentDepth = depth;
    }
    const bool nowHdr = _hdrEnabled || _modeHdrActive;
    if (depth != 0 || prevHdr || nowHdr || rc != kIOReturnSuccess) {
        NVRM_DBG("head[%u]: setDisplayMode id=%d depth=%d %ux%u dyn=0x%x col=0x%x bpcMask=0x%x vbe=%u hdr=%d->%d rc=0x%x",
                 _headIndex,
                 static_cast<int>(displayMode),
                 static_cast<int>(depth),
                 m->width,
                 m->height,
                 m->dynamicRange,
                 m->colorimetry,
                 m->bitsPerColorComponent,
                 m->verticalBlankingExtension,
                 prevHdr ? 1 : 0,
                 nowHdr ? 1 : 0,
                 rc);
    }
    NVDisplayParameterHandler *paramHandler = nullptr;
    if (rc == kIOReturnSuccess && _paramHandler != nullptr) {
        paramHandler = _paramHandler;
        paramHandler->retain();
    }
    fbGuard.unlock();
    releaseHeadTeardownHandles(td);
    if (paramHandler != nullptr) {
        paramHandler->refreshBrightness();
        paramHandler->release();
    }
    return rc;
}

IOReturn NVDADisplayFramebuffer::getStartupDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) {
    return getCurrentDisplayMode(displayMode, depth);
}

IOReturn NVDADisplayFramebuffer::setStartupDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    (void)displayMode;
    (void)depth;
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::getTimingInfoForDisplayMode(IODisplayModeID displayMode, IOTimingInformation *info) {
    if (!info || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    // The output can be embedded in a packed mode description.
    void *output = info;
    IOTimingInformation timing {};
    timing.appleTimingID = kIOTimingIDInvalid;
    if (displayMode == kOfflineModeId) {
        timing.appleTimingID = kIOTimingIDApple_0x0_0hz_Offline;
    } else if (const NVDetailedModeEntry *dm = findDetailedModeLocked(displayMode)) {
        timing.flags = kIODetailedTimingValid;
        timing.detailedInfo.v2 = dm->timing;
    } else {
        const NVDisplayModeEntry *m = findModeLocked(displayMode);
        if (!m) {
            return kIOReturnBadArgument;
        }
        if (m->hasKapiMode) {
            const struct NvKmsKapiDisplayModeTimings &t = m->kapiMode.timings;
            timing.flags = kIODetailedTimingValid;
            auto &d = timing.detailedInfo.v2;
            d.pixelClock = t.pixelClockHz;
            d.minPixelClock = t.pixelClockHz;
            d.maxPixelClock = t.pixelClockHz;
            d.signalConfig = kIODigitalSignal | (t.flags.interlaced ? kIOInterlacedCEATiming : 0U);
            d.horizontalActive = t.hVisible;
            d.horizontalBlanking = (t.hTotal > t.hVisible) ? (t.hTotal - t.hVisible) : 0U;
            d.horizontalSyncOffset = (t.hSyncStart > t.hVisible) ? (t.hSyncStart - t.hVisible) : 0U;
            d.horizontalSyncPulseWidth = (t.hSyncEnd > t.hSyncStart) ? (t.hSyncEnd - t.hSyncStart) : 0U;
            d.horizontalSyncConfig = t.flags.hSyncPos ? kIOSyncPositivePolarity : 0U;
            d.verticalActive = t.vVisible;
            d.verticalBlanking = (t.vTotal > t.vVisible) ? (t.vTotal - t.vVisible) : 0U;
            d.verticalSyncOffset = (t.vSyncStart > t.vVisible) ? (t.vSyncStart - t.vVisible) : 0U;
            d.verticalSyncPulseWidth = (t.vSyncEnd > t.vSyncStart) ? (t.vSyncEnd - t.vSyncStart) : 0U;
            d.verticalSyncConfig = t.flags.vSyncPos ? kIOSyncPositivePolarity : 0U;
            // Static base modes represent fixed-refresh SDR timings; CoreDisplay synthesizes
            // Fixed+Variable VRR and HDR/BT.2100 pairs via detailed timings from EDID + IOFBTimingRange.
            d.verticalBlankingExtension = 0U;
            d.pixelEncoding = _pixelEncoding;
            d.bitsPerColorComponent = colorBpcToMask(_colorBpc);
            d.colorimetry = kIOColorimetryNativeRGB;
            d.dynamicRange = kIODynamicRangeSDR;
        }
    }
    memcpy(output, &timing, sizeof(timing));
    return kIOReturnSuccess;
}

static bool decodeDetailedMode(const IODetailedTimingInformationV2 &dt, NVDisplayModeEntry &mode) {
    if (!dt.horizontalActive ||
        !dt.verticalActive ||
        !dt.pixelClock ||
        dt.pixelClock > UINT32_MAX ||
        static_cast<uint64_t>(dt.horizontalActive) + dt.horizontalBlanking > UINT16_MAX ||
        static_cast<uint64_t>(dt.verticalActive) + dt.verticalBlanking > UINT16_MAX ||
        dt.horizontalSyncOffset > dt.horizontalBlanking ||
        dt.horizontalSyncPulseWidth > dt.horizontalBlanking - dt.horizontalSyncOffset ||
        dt.verticalSyncOffset > dt.verticalBlanking ||
        dt.verticalSyncPulseWidth > dt.verticalBlanking - dt.verticalSyncOffset) {
        return false;
    }
    // EVO3/EVO4 NVKMS does not support 90/270 hardware scanout rotation or single-axis reflection;
    // reject swapped-axis and reflection modes so macOS uses GPU-composited IOFBTransform.
    const bool invertX = (dt.scalerFlags & kIOScaleInvertX) != 0U;
    const bool invertY = (dt.scalerFlags & kIOScaleInvertY) != 0U;
    if ((dt.scalerFlags & kIOScaleSwapAxes) != 0U || (invertX != invertY)) {
        return false;
    }
    const uint32_t logicalW = (dt.horizontalScaled > 0U) ? dt.horizontalScaled : dt.horizontalActive;
    const uint32_t logicalH = (dt.verticalScaled > 0U) ? dt.verticalScaled : dt.verticalActive;
    if (logicalW > UINT16_MAX || logicalH > UINT16_MAX) {
        return false;
    }
    mode.width = logicalW;
    mode.height = logicalH;
    mode.strideBytes = alignPitch256(logicalW, 4U);
    mode.preferred = false;
    mode.hasKapiMode = true;
    mode.isDetailedMode = true;
    mode.interlaced = (dt.signalConfig & kIOInterlacedCEATiming) != 0U;
    mode.pixelEncoding = dt.pixelEncoding;
    mode.bitsPerColorComponent = dt.bitsPerColorComponent;
    mode.colorimetry = dt.colorimetry;
    mode.dynamicRange = dt.dynamicRange;
    mode.verticalBlankingExtension = dt.verticalBlankingExtension;
    mode.vrrMaxStretch = dt.__reservedB[0];
    mode.vrrMaxShrink = dt.__reservedB[1];
    mode.scalerFlags = dt.scalerFlags;

    struct NvKmsKapiDisplayModeTimings &t = mode.kapiMode.timings;
    t.pixelClockHz = static_cast<NvU32>(dt.pixelClock);
    t.hVisible = dt.horizontalActive;
    t.hSyncStart = dt.horizontalActive + dt.horizontalSyncOffset;
    t.hSyncEnd = t.hSyncStart + dt.horizontalSyncPulseWidth;
    t.hTotal = dt.horizontalActive + dt.horizontalBlanking;
    t.vVisible = dt.verticalActive;
    t.vSyncStart = dt.verticalActive + dt.verticalSyncOffset;
    t.vSyncEnd = t.vSyncStart + dt.verticalSyncPulseWidth;
    t.vTotal = dt.verticalActive + dt.verticalBlanking;
    t.flags.interlaced = mode.interlaced ? 1 : 0;
    const uint64_t totalPx = static_cast<uint64_t>(t.hTotal) * static_cast<uint64_t>(t.vTotal);
    const uint64_t refresh = (dt.pixelClock << 16) / totalPx;
    if (refresh > UINT32_MAX) {
        return false;
    }
    t.refreshRate = static_cast<NvU32>((dt.pixelClock * 1000ULL) / totalPx);
    mode.refreshHz16_16 = static_cast<uint32_t>(refresh);
    if ((dt.horizontalSyncConfig & kIOSyncPositivePolarity) != 0U) {
        t.flags.hSyncPos = 1;
    } else {
        t.flags.hSyncNeg = 1;
    }
    if ((dt.verticalSyncConfig & kIOSyncPositivePolarity) != 0U) {
        t.flags.vSyncPos = 1;
    } else {
        t.flags.vSyncNeg = 1;
    }
    return true;
}

IOReturn NVDADisplayFramebuffer::validateDetailedTiming(void *description, IOByteCount descripSize) {
    if (description == nullptr) {
        return kIOReturnBadArgument;
    }
    const void *timing = description;
    if (descripSize == sizeof(IOFBDisplayModeDescription)) {
        timing = static_cast<const uint8_t *>(description) +
                 offsetof(IOFBDisplayModeDescription, timingInfo.detailedInfo.v2);
    } else if (descripSize != sizeof(IODetailedTimingInformationV2)) {
        return kIOReturnBadArgument;
    }

    // A packed display mode can place the 64-bit timing fields at a four-byte boundary.
    IODetailedTimingInformationV2 dt;
    memcpy(&dt, timing, sizeof(dt));
    NVDisplayModeEntry mode {};
    if (!decodeDetailedMode(dt, mode)) {
        return kIOReturnUnsupportedMode;
    }

    NvKmsKapiDisplay dpy = 0;
    bool vrrSupported = false;
    bool hdrSupported = false;
    uint32_t maxVbeAllowed = 0U;
    {
        NVScopedLock fbGuard(_fbLock);
        if (!_connected || _displayHandle == 0) {
            return kIOReturnUnsupportedMode;
        }
        dpy = _displayHandle;
        vrrSupported = _vrrSupported;
        hdrSupported = _hdrSupported;
        if (dt.verticalBlankingExtension > 0U && vrrSupported) {
            maxVbeAllowed = computeModeVbeLocked(mode.kapiMode.timings);
        }
    }
    if (dt.verticalBlankingExtension > 0U &&
        (!vrrSupported || maxVbeAllowed == 0U || dt.verticalBlankingExtension > maxVbeAllowed)) {
        return kIOReturnUnsupportedMode;
    }
    if (isDynamicRangeHdr(dt.dynamicRange) && !hdrSupported) {
        return kIOReturnUnsupportedMode;
    }

    if (_adapter == nullptr || _adapter->nvkmsKapiTable.validateDisplayMode == nullptr) {
        return kIOReturnUnsupportedMode;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnUnsupportedMode;
    }

    if (!_adapter->nvkmsKapiTable.validateDisplayMode(dev, dpy, &mode.kapiMode)) {
        return kIOReturnUnsupportedMode;
    }
    if (descripSize == sizeof(IOFBDisplayModeDescription)) {
        IODisplayModeInformation info {};
        describeDisplayMode(mode, &info);
        memcpy(static_cast<uint8_t *>(description) + offsetof(IOFBDisplayModeDescription, info), &info, sizeof(info));
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::setDetailedTimings(OSArray *array) {
    if (_fbLock == nullptr) {
        return kIOReturnNotReady;
    }
    if (array != nullptr) {
        setProperty(kIOFBDetailedTimingsKey, array);
    } else {
        removeProperty(kIOFBDetailedTimingsKey);
    }

    const unsigned int count = (array != nullptr) ? array->getCount() : 0U;
    const uint32_t needed = (count > kMaxDetailedModes) ? kMaxDetailedModes : static_cast<uint32_t>(count);

    NVDetailedModeEntry *grownBuf = nullptr;
    uint32_t grownCap = 0U;
    NVDetailedModeEntry *oldBuf = nullptr;
    uint32_t oldCap = 0U;
    {
        NVScopedLock fbGuard(_fbLock);
        if (needed > _detailedModeCapacity) {
            grownCap = needed;
        }
    }
    if (grownCap > 0U) {
        grownBuf = static_cast<NVDetailedModeEntry *>(IOMallocZero(sizeof(NVDetailedModeEntry) * grownCap));
        if (grownBuf == nullptr) {
            return kIOReturnNoMemory;
        }
    }

    {
        NVScopedLock fbGuard(_fbLock);
        if (grownBuf != nullptr && grownCap > _detailedModeCapacity) {
            oldBuf = _detailedModes;
            oldCap = _detailedModeCapacity;
            _detailedModes = grownBuf;
            _detailedModeCapacity = grownCap;
            grownBuf = nullptr;
        }
        _detailedModeCount = 0;
        if (array != nullptr && _detailedModes != nullptr) {
            for (unsigned int i = 0; i < count && _detailedModeCount < _detailedModeCapacity; ++i) {
                OSData *data = OSDynamicCast(OSData, array->getObject(i));
                if (data == nullptr || data->getLength() < sizeof(IODetailedTimingInformationV2)) {
                    continue;
                }
                const void *bytes = data->getBytesNoCopy();
                if (bytes == nullptr) {
                    continue;
                }
                NVDetailedModeEntry &dst = _detailedModes[_detailedModeCount];
                memset(&dst, 0, sizeof(dst));
                memcpy(&dst.timing, bytes, sizeof(IODetailedTimingInformationV2));

                const IODetailedTimingInformationV2 &dt = dst.timing;
                // Public headers name offset 0 __reservedA[0]; IOGraphicsFamily stores detailedTimingModeID there.
                const auto modeId = static_cast<IODisplayModeID>(dt.__reservedA[0]);
                if (modeId == 0 || modeId == -1 || modeId == kOfflineModeId || !decodeDetailedMode(dt, dst.mode)) {
                    continue;
                }
                dst.mode.modeId = modeId;
                ++_detailedModeCount;
            }
        }
    }
    if (grownBuf != nullptr) {
        IOFree(grownBuf, sizeof(NVDetailedModeEntry) * grownCap);
    }
    if (oldBuf != nullptr && oldCap > 0U) {
        IOFree(oldBuf, sizeof(NVDetailedModeEntry) * oldCap);
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::getAttribute(IOSelect attribute, uintptr_t *value) {
    if (!value) {
        return kIOReturnBadArgument;
    }
    switch (attribute) {
    case kIOHardwareCursorAttribute:
        *value = (_adapter != nullptr &&
                  _adapter->nvkmsResInfo != nullptr &&
                  _adapter->nvkmsResInfo->caps.maxCursorSizeInPixels > 0U)
                     ? 1U
                     : 0U;
        return kIOReturnSuccess;
    case kIOMirrorAttribute:
    case kIOMirrorDefaultAttribute:
    case kIOVRAMSaveAttribute:
        *value = 0U;
        return kIOReturnSuccess;
    case kIOFBDisplayState: {
        NVScopedLock fbGuard(_fbLock);
        *value = (_connected && _currentModeId != kOfflineModeId && !_dpmsOff) ? kIOFBDisplayState_AlreadyActive : 0U;
        return kIOReturnSuccess;
    }
    case kIOFBVariableRefreshRate: {
        NVScopedLock fbGuard(_fbLock);
        *value = _vrrSupported ? 1U : 0U;
        return kIOReturnSuccess;
    }
    case kIOWindowServerActiveAttribute: {
        NVScopedLock fbGuard(_fbLock);
        *value = _wsaaState;
        return kIOReturnSuccess;
    }
    case kIOPowerStateAttribute:
    case kIOPowerAttribute: {
        NVScopedLock fbGuard(_fbLock);
        *value = _powerState;
        return kIOReturnSuccess;
    }
    default:
        return super::getAttribute(attribute, value);
    }
}

IOReturn NVDADisplayFramebuffer::setAttribute(IOSelect attribute, uintptr_t value) {
    switch (attribute) {
    case kIOWindowServerActiveAttribute: {
        NVScopedLock fbGuard(_fbLock);
        _wsaaState = static_cast<uint32_t>(value);
        return kIOReturnSuccess;
    }

    case kIOFBVariableRefreshRate: {
        NVScopedLock fbGuard(_fbLock);
        const bool prevAttr = _vrrAttrEnabled;
        _vrrAttrEnabled = _vrrSupported && (value != 0U);
        const bool wantVrr = _vrrSupported && (_vrrAttrEnabled || _modeVrrActive);
        IOReturn rc = kIOReturnSuccess;
        if (_adapter != nullptr && _headIndex < NVKMS_KAPI_MAX_HEADS) {
            NVNvkmsDeviceRef devRef(_adapter);
            NVScopedLock flipGuard(_adapter->displayFlipLock);
            NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
            const bool prevHeadVrr = head.vrrEnabled;
            const bool changed = (prevHeadVrr != wantVrr);
            head.vrrEnabled = wantVrr;
            if (changed && devRef.get() != nullptr && head.modeActive && !head.dpmsOff && head.activeDisplay != 0) {
                rc = NVRMOpenRegistry::nvkmsCommitVrrStateLocked(_adapter, _headIndex, devRef.get());
                if (rc != kIOReturnSuccess) {
                    head.vrrEnabled = prevHeadVrr;
                    _vrrAttrEnabled = prevAttr;
                }
            }
        }
        return rc;
    }

    case kIOFBHDRMetaDataAttribute: {
        NVScopedLock fbGuard(_fbLock);
        const auto *hdr = reinterpret_cast<const IOFBHDRMetaData *>(value);
        if (hdr != nullptr && !_hdrSupported) {
            return kIOReturnUnsupported;
        }
        NvKmsHDRStaticMetadata metadata {};
        const auto eotf = hdr ? NVKMS_INFOFRAME_EOTF_ST2084 : NVKMS_INFOFRAME_EOTF_SDR_GAMMA;
        if (hdr) {
            metadata.displayPrimaries[0].x = hdr->v1.displayPrimary_X0;
            metadata.displayPrimaries[0].y = hdr->v1.displayPrimary_Y0;
            metadata.displayPrimaries[1].x = hdr->v1.displayPrimary_X1;
            metadata.displayPrimaries[1].y = hdr->v1.displayPrimary_Y1;
            metadata.displayPrimaries[2].x = hdr->v1.displayPrimary_X2;
            metadata.displayPrimaries[2].y = hdr->v1.displayPrimary_Y2;
            metadata.whitePoint.x = hdr->v1.displayPrimary_X;
            metadata.whitePoint.y = hdr->v1.displayPrimary_Y;
            metadata.maxDisplayMasteringLuminance = hdr->v1.desiredLuminance_Max;
            metadata.minDisplayMasteringLuminance = hdr->v1.desiredLuminance_Min;
            metadata.maxCLL = hdr->v1.desiredLightLevel_Max;
            metadata.maxFALL = hdr->v1.desiredLightLevel_Avg;
            // Fall back to EDID CTA-861 defaults if macOS sends zeroed mastering/luminance metadata.
            if (_hasEdidHdrMeta) {
                if (metadata.displayPrimaries[0].x == 0U && metadata.displayPrimaries[0].y == 0U) {
                    memcpy(metadata.displayPrimaries, _defaultHdrMeta.displayPrimaries, sizeof(metadata.displayPrimaries));
                    metadata.whitePoint = _defaultHdrMeta.whitePoint;
                }
                if (metadata.maxDisplayMasteringLuminance == 0U) {
                    metadata.maxDisplayMasteringLuminance = _defaultHdrMeta.maxDisplayMasteringLuminance;
                }
                if (metadata.minDisplayMasteringLuminance == 0U) {
                    metadata.minDisplayMasteringLuminance = _defaultHdrMeta.minDisplayMasteringLuminance;
                }
                if (metadata.maxCLL == 0U) {
                    metadata.maxCLL = _defaultHdrMeta.maxCLL;
                }
                if (metadata.maxFALL == 0U) {
                    metadata.maxFALL = _defaultHdrMeta.maxFALL;
                }
            }
        }
        NVHeadTeardownHandles td {};
        const IOReturn rc = commitHdrUpdate(hdr != nullptr, eotf, metadata, td);
        if (rc == kIOReturnSuccess) {
            _hdrEnabled = (hdr != nullptr);
            if (hdr == nullptr) {
                _modeHdrActive = false;
            }
            _hdrEotf = eotf;
            _hdrMeta = metadata;
        }
        NVRM_DBG("head[%u]: kIOFBHDRMetaDataAttribute en=%d maxLum=%u minLum=%u maxCLL=%u maxFALL=%u rc=0x%x",
                 _headIndex,
                 hdr ? 1 : 0,
                 metadata.maxDisplayMasteringLuminance,
                 metadata.minDisplayMasteringLuminance,
                 metadata.maxCLL,
                 metadata.maxFALL,
                 rc);
        fbGuard.unlock();
        releaseHeadTeardownHandles(td);
        return rc;
    }

    case kIOPowerAttribute: {
        const unsigned long newState = static_cast<unsigned long>(value);
        unsigned long oldState = 0UL;
        {
            NVScopedLock fbGuard(_fbLock);
            oldState = _powerState;
        }
        if (newState == oldState) {
            return kIOReturnSuccess;
        }
        NVRM_DBG("head[%u]: power %lu -> %lu", _headIndex, oldState, newState);
        // States 0 (sleep) and 1 (doze) blank the display; only state >= 2 drives scanout.
        const bool wasOn = (oldState >= 2UL);
        const bool wantOn = (newState >= 2UL);
        // IOFramebuffer::handleEvent() checks controller->onPowerThread(); invoke synchronously outside _fbLock.
        if (wasOn && !wantOn) {
            (void)handleEvent(kIOFBNotifyWillPowerOff, nullptr);
            (void)handleEvent(kIOFBNotifyWillPowerOff, reinterpret_cast<void *>(1));
        }
        IOReturn result = kIOReturnSuccess;
        NVHeadTeardownHandles td {};
        {
            NVScopedLock fbGuard(_fbLock);
            if (wasOn != wantOn) {
                result = applyNvkmsDpms(!wantOn, td);
            }
            if (result == kIOReturnSuccess) {
                _powerState = newState;
            }
        }
        releaseHeadTeardownHandles(td);
        if (wasOn != wantOn && (result == kIOReturnSuccess ? wantOn : wasOn)) {
            (void)handleEvent(kIOFBNotifyDidPowerOn, reinterpret_cast<void *>(1));
        }
        return result;
    }

    // System shutdown and restart messages are not display power-state transitions.
    case kIOSystemPowerAttribute:
    case kIOVRAMSaveAttribute:
        return kIOReturnSuccess;

    default:
        return super::setAttribute(attribute, value);
    }
}

IOReturn NVDADisplayFramebuffer::getAttributeForConnection(IOIndex connectIndex, IOSelect attribute, uintptr_t *value) {
    static constexpr uintptr_t kModeRGB = 0x01U;
    static constexpr uintptr_t kModeYCbCr422 = 0x10U;
    static constexpr uintptr_t kModeYCbCr444 = 0x100U;
    if (connectIndex != 0) {
        return kIOReturnBadArgument;
    }
    switch (attribute) {
    case kConnectionSupportsHLDDCSense:
        return kIOReturnSuccess;
    case kConnectionSupportsAppleSense: {
        NVScopedLock guard(_fbLock);
        return _internalPanel ? kIOReturnSuccess : kIOReturnUnsupported;
    }
    case kConnectionFlags: {
        NVScopedLock guard(_fbLock);
        if (value) {
            *value = _internalPanel ? kIOConnectionBuiltIn : 0U;
        }
        return kIOReturnSuccess;
    }
    case kConnectionChanged:
        return kIOReturnSuccess;
    case kConnectionEnable:
    case kConnectionCheckEnable:
        if (value) {
            NVScopedLock fbGuard(_fbLock);
            *value = (_connected || _usingBootConsoleFallback) ? 1U : 0U;
        }
        return kIOReturnSuccess;
    case kConnectionColorModesSupported:
        if (value) {
            *value = kModeRGB | kModeYCbCr422 | kModeYCbCr444;
        }
        return kIOReturnSuccess;
    case kConnectionColorMode:
    case kConnectionControllerColorDepth: {
        NVScopedLock fbGuard(_fbLock);
        // The legacy connection selectors have no representation for 4:2:0.
        if (_pixelEncoding == kIOPixelEncodingYCbCr420) {
            return kIOReturnUnsupported;
        }
        if (value) {
            if (attribute == kConnectionColorMode) {
                *value = _pixelEncoding == kIOPixelEncodingYCbCr422   ? kModeYCbCr422
                         : _pixelEncoding == kIOPixelEncodingYCbCr444 ? kModeYCbCr444
                                                                      : kModeRGB;
            } else {
                *value = connectionDepthMask(_pixelEncoding, _colorBpc);
            }
        }
        return kIOReturnSuccess;
    }
    case kConnectionColorDepthsSupported:
    case kConnectionControllerDepthsSupported:
        if (value) {
            NVScopedLock fbGuard(_fbLock);
            *value = kIODisplayRGBColorComponentBits8 |
                     kIODisplayRGBColorComponentBits10 |
                     kIODisplayRGBColorComponentBits12;
            if (_pixelEncoding != kIOPixelEncodingYCbCr420) {
                *value |= connectionDepthMask(_pixelEncoding, _colorBpc);
            }
        }
        return kIOReturnSuccess;
    case kConnectionControllerDitherControl:
        if (value) {
            *value = kIODisplayDitherDefault;
        }
        return kIOReturnSuccess;
    case kConnectionEnableAudio:
        if (value) {
            *value = 1U;
        }
        return kIOReturnSuccess;
    default:
        return super::getAttributeForConnection(connectIndex, attribute, value);
    }
}

IOReturn NVDADisplayFramebuffer::setAttributeForConnection(IOIndex connectIndex, IOSelect attribute, uintptr_t value) {
    if (connectIndex != 0) {
        return kIOReturnBadArgument;
    }
    switch (attribute) {
    case kConnectionPower: {
        NVScopedLock fbGuard(_fbLock);
        NVHeadTeardownHandles td {};
        const IOReturn rc = applyNvkmsDpms(value == kIODisplayPowerStateOff, td);
        fbGuard.unlock();
        releaseHeadTeardownHandles(td);
        return rc;
    }
    case kConnectionProbe:
        refreshDisplayState(0, true, true);
        return kIOReturnSuccess;
    case kConnectionHandleDisplayPortEvent:
        if (value == kIODPEventStart || value == kIODPEventForceRetrain) {
            refreshDisplayState(0, true);
        }
        return kIOReturnSuccess;
    case kConnectionPostWake:
    case kConnectionEnableAudio:
    case kConnectionColorMode:
    case kConnectionControllerColorDepth:
    case kConnectionControllerDitherControl:
        return kIOReturnSuccess;
    default:
        return super::setAttributeForConnection(connectIndex, attribute, value);
    }
}

IOReturn NVDADisplayFramebuffer::getAppleSense(
    IOIndex connectIndex, UInt32 *senseType, UInt32 *primary, UInt32 *extended, UInt32 *displayType) {
    if (connectIndex != 0) {
        return kIOReturnBadArgument;
    }
    NVScopedLock guard(_fbLock);
    if (!_internalPanel) {
        return kIOReturnUnsupported;
    }
    if (senseType) {
        *senseType = 0x40C0U | kIOConnectionBuiltIn;
    }
    if (primary) {
        *primary = 0x90U;
    }
    if (extended) {
        *extended = 0xFFU;
    }
    if (displayType) {
        *displayType = kPanelTFTConnect;
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::connectFlags(IOIndex connectIndex, IODisplayModeID displayMode, IOOptionBits *flags) {
    if (connectIndex != 0 || !flags || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (displayMode == kOfflineModeId) {
        *flags = 0U;
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (!m) {
        return kIOReturnBadArgument;
    }
    *flags = kDisplayModeValidFlag | kDisplayModeSafeFlag | (m->preferred ? kDisplayModeDefaultFlag : 0U);
    return kIOReturnSuccess;
}

bool NVDADisplayFramebuffer::hasDDCConnect(IOIndex connectIndex) {
    if (connectIndex != 0) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    return _connected && _edidLength >= 128U;
}

IOReturn NVDADisplayFramebuffer::getDDCBlock(IOIndex connectIndex,
                                             UInt32 blockNumber,
                                             IOSelect blockType,
                                             IOOptionBits options,
                                             UInt8 *data,
                                             IOByteCount *length) {
    (void)options;
    if (connectIndex != 0 || blockType != kIODDCBlockTypeEDID || blockNumber == 0 || !data || !length) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    const uint32_t offset = (blockNumber - 1U) * 128U;
    if (!_connected || offset + 128U > _edidLength || *length < 128U) {
        return kIOReturnUnsupported;
    }
    memcpy(data, _edidData + offset, 128U);
    *length = 128U;
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::doI2CRequest(UInt32 bus, struct IOI2CBusTiming *timing, struct IOI2CRequest *request) {
    (void)timing;
    if (bus != 0 || request == nullptr) {
        return kIOReturnBadArgument;
    }

    NvKmsKapiDisplay dpy = 0;
    NvKmsConnectorSignalFormat sigFmt = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
    {
        NVScopedLock fbGuard(_fbLock);
        if (!_connected || _displayHandle == 0) {
            request->result = kIOReturnNoDevice;
            return kIOReturnNoDevice;
        }
        dpy = _displayHandle;
        sigFmt = _signalFormat;
    }

    const bool isDp = (sigFmt == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP);
    const bool useSubAddr = ((request->commFlags & kIOI2CUseSubAddressCommFlag) != 0U);
    auto *sendPtr = reinterpret_cast<uint8_t *>(request->sendBuffer);
    auto *replyPtr = reinterpret_cast<uint8_t *>(request->replyBuffer);
    IOReturn rc = kIOReturnSuccess;

    // Native DisplayPort AUX (DPCD 20-bit address).
    if (request->sendTransactionType == kIOI2CDisplayPortNativeTransactionType ||
        request->replyTransactionType == kIOI2CDisplayPortNativeTransactionType) {
        if (!isDp) {
            request->result = kIOReturnUnsupportedMode;
            return kIOReturnUnsupportedMode;
        }
        if (request->sendTransactionType == kIOI2CDisplayPortNativeTransactionType && request->sendBytes > 0U) {
            uint32_t len = request->sendBytes;
            rc = NVRMOpenRegistry::rmDisplayDpAuxNative(_adapter, dpy, request->sendAddress, true, sendPtr, &len);
            request->sendBytes = len;
        }
        if (rc == kIOReturnSuccess &&
            request->replyTransactionType == kIOI2CDisplayPortNativeTransactionType &&
            request->replyBytes > 0U) {
            uint32_t len = request->replyBytes;
            rc = NVRMOpenRegistry::rmDisplayDpAuxNative(_adapter, dpy, request->replyAddress, false, replyPtr, &len);
            request->replyBytes = len;
        }
        request->result = rc;
        if (rc == kIOReturnSuccess && request->completion != nullptr) {
            request->completion(request);
        }
        return rc;
    }

    // Copy send payload if sendBuffer and replyBuffer overlap so write phase does not corrupt read phase.
    uint8_t *sendStage = sendPtr;
    uint32_t sendStageSize = 0U;
    if (request->sendTransactionType != kIOI2CNoTransactionType &&
        request->replyTransactionType != kIOI2CNoTransactionType &&
        sendPtr != nullptr &&
        replyPtr != nullptr &&
        request->sendBytes > 0U &&
        request->replyBytes > 0U &&
        request->sendBytes <= 4096U) {
        const uintptr_t sendStart = reinterpret_cast<uintptr_t>(sendPtr);
        const uintptr_t replyStart = reinterpret_cast<uintptr_t>(replyPtr);
        const bool rangesOverlap = (sendStart <= replyStart)
                                       ? ((replyStart - sendStart) < static_cast<uintptr_t>(request->sendBytes))
                                       : ((sendStart - replyStart) < static_cast<uintptr_t>(request->replyBytes));
        if (rangesOverlap) {
            sendStage = static_cast<uint8_t *>(IOMalloc(request->sendBytes));
            if (sendStage == nullptr) {
                request->result = kIOReturnNoMemory;
                return kIOReturnNoMemory;
            }
            memcpy(sendStage, sendPtr, request->sendBytes);
            sendStageSize = request->sendBytes;
        }
    }

    const bool combined = (request->sendTransactionType == kIOI2CCombinedTransactionType) ||
                          (request->replyTransactionType == kIOI2CCombinedTransactionType);

    if (isDp) {
        // I2C-over-AUX uses 7-bit slave address (macOS IOI2CRequest stores 8-bit shifted address).
        if (request->sendTransactionType != kIOI2CNoTransactionType) {
            const uint32_t addr7 = (request->sendAddress >> 1) & 0x7FU;
            const bool mot = combined && (request->replyTransactionType != kIOI2CNoTransactionType);
            if (useSubAddr) {
                uint8_t sub = request->sendSubAddress;
                uint32_t one = 1U;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(
                    _adapter, dpy, addr7, true, (request->sendBytes > 0U) || mot, &sub, &one);
            }
            if (rc == kIOReturnSuccess && (request->sendBytes > 0U || !useSubAddr)) {
                uint32_t len = request->sendBytes;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(_adapter, dpy, addr7, true, mot, sendStage, &len);
                request->sendBytes = len;
            }
        }
        if (rc == kIOReturnSuccess && request->replyTransactionType != kIOI2CNoTransactionType) {
            if (request->minReplyDelay > 0ULL) {
                uint64_t delayNs = 0ULL;
                absolutetime_to_nanoseconds(request->minReplyDelay, &delayNs);
                if (delayNs >= 1000000ULL) {
                    IOSleep(static_cast<unsigned int>(delayNs / 1000000ULL));
                } else if (delayNs >= 1000ULL) {
                    IODelay(static_cast<unsigned int>(delayNs / 1000ULL));
                }
            }
            const uint32_t addr7 = (request->replyAddress >> 1) & 0x7FU;
            if (useSubAddr && request->sendTransactionType == kIOI2CNoTransactionType) {
                uint8_t sub = request->replySubAddress;
                uint32_t one = 1U;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(_adapter, dpy, addr7, true, true, &sub, &one);
            }
            if (rc == kIOReturnSuccess) {
                uint32_t len = request->replyBytes;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(_adapter, dpy, addr7, false, false, replyPtr, &len);
                request->replyBytes = len;
            }
        }
    } else {
        // Native HDMI/TMDS I2C via NV40_I2C.
        if (combined &&
            request->sendTransactionType != kIOI2CNoTransactionType &&
            request->replyTransactionType != kIOI2CNoTransactionType &&
            request->sendBytes == 1U &&
            sendStage != nullptr &&
            (request->sendAddress & 0xFEU) == (request->replyAddress & 0xFEU)) {
            rc = NVRMOpenRegistry::rmDisplayI2cTransfer(_adapter,
                                                        dpy,
                                                        static_cast<uint8_t>(request->replyAddress & 0xFEU),
                                                        true,
                                                        sendStage[0],
                                                        false,
                                                        replyPtr,
                                                        request->replyBytes);
        } else {
            if (request->sendTransactionType != kIOI2CNoTransactionType) {
                rc = NVRMOpenRegistry::rmDisplayI2cTransfer(_adapter,
                                                            dpy,
                                                            static_cast<uint8_t>(request->sendAddress & 0xFEU),
                                                            useSubAddr,
                                                            request->sendSubAddress,
                                                            true,
                                                            sendStage,
                                                            request->sendBytes);
            }
            if (rc == kIOReturnSuccess && request->replyTransactionType != kIOI2CNoTransactionType) {
                if (request->minReplyDelay > 0ULL) {
                    uint64_t delayNs = 0ULL;
                    absolutetime_to_nanoseconds(request->minReplyDelay, &delayNs);
                    if (delayNs >= 1000000ULL) {
                        IOSleep(static_cast<unsigned int>(delayNs / 1000000ULL));
                    } else if (delayNs >= 1000ULL) {
                        IODelay(static_cast<unsigned int>(delayNs / 1000ULL));
                    }
                }
                rc = NVRMOpenRegistry::rmDisplayI2cTransfer(
                    _adapter,
                    dpy,
                    static_cast<uint8_t>(request->replyAddress & 0xFEU),
                    useSubAddr && (request->sendTransactionType == kIOI2CNoTransactionType),
                    request->replySubAddress,
                    false,
                    replyPtr,
                    request->replyBytes);
            }
        }
    }

    if (sendStageSize > 0U && sendStage != nullptr) {
        IOFree(sendStage, sendStageSize);
    }

    if (rc == kIOReturnSuccess &&
        request->replyTransactionType == kIOI2CDDCciReplyTransactionType &&
        replyPtr != nullptr &&
        request->replyBytes >= 2U) {
        const uint32_t ddcLen = (static_cast<uint32_t>(replyPtr[1]) & 0x7FU) + 3U;
        if (ddcLen < request->replyBytes) {
            request->replyBytes = ddcLen;
        }
    }

    request->result = rc;
    if (rc == kIOReturnSuccess && request->completion != nullptr) {
        request->completion(request);
    }
    return rc;
}

IOReturn NVDADisplayFramebuffer::setGammaTable(UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data) {
    return setGammaTable(channelCount, dataCount, dataWidth, data, false);
}

IOReturn NVDADisplayFramebuffer::setGammaTable(
    UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data, bool syncToVBL) {
    (void)syncToVBL;
    if (data == nullptr ||
        dataCount == 0U ||
        dataCount > kMaxGammaEntries ||
        (channelCount != 1U && channelCount != 3U) ||
        dataWidth == 0U ||
        dataWidth > 16U) {
        return kIOReturnBadArgument;
    }

    NVScopedLock fbGuard(_fbLock);
    if (_gammaCache == nullptr) {
        return kIOReturnNoMemory;
    }

    uint16_t *dstR = _gammaCache;
    uint16_t *dstG = _gammaCache + kMaxGammaEntries;
    uint16_t *dstB = _gammaCache + (2U * kMaxGammaEntries);
    const uint32_t maxRaw = (1U << dataWidth) - 1U;

    if (dataWidth <= 8U) {
        const auto *src = static_cast<const uint8_t *>(data);
        for (uint32_t i = 0; i < dataCount; ++i) {
            uint32_t rRaw = src[i];
            uint32_t gRaw = (channelCount == 3U) ? src[dataCount + i] : rRaw;
            uint32_t bRaw = (channelCount == 3U) ? src[(2U * dataCount) + i] : rRaw;
            if (rRaw > maxRaw) {
                rRaw = maxRaw;
            }
            if (gRaw > maxRaw) {
                gRaw = maxRaw;
            }
            if (bRaw > maxRaw) {
                bRaw = maxRaw;
            }
            dstR[i] = static_cast<uint16_t>((rRaw * 65535U + (maxRaw >> 1)) / maxRaw);
            dstG[i] = static_cast<uint16_t>((gRaw * 65535U + (maxRaw >> 1)) / maxRaw);
            dstB[i] = static_cast<uint16_t>((bRaw * 65535U + (maxRaw >> 1)) / maxRaw);
        }
    } else {
        const auto *src = static_cast<const uint16_t *>(data);
        for (uint32_t i = 0; i < dataCount; ++i) {
            uint32_t rRaw = src[i];
            uint32_t gRaw = (channelCount == 3U) ? src[dataCount + i] : rRaw;
            uint32_t bRaw = (channelCount == 3U) ? src[(2U * dataCount) + i] : rRaw;
            if (rRaw > maxRaw) {
                rRaw = maxRaw;
            }
            if (gRaw > maxRaw) {
                gRaw = maxRaw;
            }
            if (bRaw > maxRaw) {
                bRaw = maxRaw;
            }
            dstR[i] = static_cast<uint16_t>((rRaw * 65535U + (maxRaw >> 1)) / maxRaw);
            dstG[i] = static_cast<uint16_t>((gRaw * 65535U + (maxRaw >> 1)) / maxRaw);
            dstB[i] = static_cast<uint16_t>((bRaw * 65535U + (maxRaw >> 1)) / maxRaw);
        }
    }

    _gammaCount = dataCount;
    _gammaDirty = true;
    return commitOlutUpdate();
}

IOReturn NVDADisplayFramebuffer::setCursorImage(void *cursorImage) {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        !_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice == nullptr ||
        _adapter->nvkmsResInfo == nullptr) {
        return kIOReturnUnsupported;
    }
    const uint32_t cursorDim = _adapter->nvkmsResInfo->caps.maxCursorSizeInPixels;
    if (cursorDim != 256U) {
        return kIOReturnUnsupported;
    }

    IOHardwareCursorDescriptor desc {};
    desc.majorVersion = kHardwareCursorDescriptorMajorVersion;
    desc.minorVersion = kHardwareCursorDescriptorMinorVersion;
    desc.width = cursorDim;
    desc.height = cursorDim;
    desc.bitDepth = kIO32ARGBPixelFormat;
    desc.supportedSpecialEncodings = kTransparentEncodedPixel;
    desc.specialEncodings[kTransparentEncoding] = 0U;

    IOHardwareCursorInfo info {};
    info.majorVersion = kHardwareCursorInfoMajorVersion;
    info.minorVersion = kHardwareCursorInfoMinorVersion;

    // IOFramebuffer also passes a null image for frame zero. The converter distinguishes the probe.
    const size_t stagingBytes = static_cast<size_t>(cursorDim) * static_cast<size_t>(cursorDim) * 4U;
    auto *staging = static_cast<uint8_t *>(IOMallocZero(stagingBytes));
    if (staging == nullptr) {
        return kIOReturnNoMemory;
    }

    info.hardwareCursorData = staging;
    if (!convertCursorImage(cursorImage, &desc, &info)) {
        IOFree(staging, stagingBytes);
        return kIOReturnUnsupported;
    }

    const uint32_t srcW = info.cursorWidth;
    const uint32_t srcH = info.cursorHeight;
    if (!srcW || srcW > cursorDim || !srcH || srcH > cursorDim) {
        IOFree(staging, stagingBytes);
        return kIOReturnBadArgument;
    }
    const uint32_t pitchBytes = alignPitch256(cursorDim, 4U);
    const uint64_t allocBytes = (static_cast<uint64_t>(pitchBytes) * cursorDim + 4095ULL) & ~4095ULL;

    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    if (kapi.allocateMemory == nullptr || kapi.createSurface == nullptr || kapi.mapMemory == nullptr) {
        IOFree(staging, stagingBytes);
        return kIOReturnUnsupported;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        IOFree(staging, stagingBytes);
        return kIOReturnUnsupported;
    }

    NVScopedLock fbGuard(_fbLock);
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!_adapter->displayFlipScratch ||
        _adapter->nvkmsKapiDevice != dev ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        IOFree(staging, stagingBytes);
        return kIOReturnNotReady;
    }
    const uint32_t nextSlot = head.nextCursorSlot();
    const bool needAlloc = head.cursorSurf[nextSlot] == nullptr;
    void *slotCpu = head.cursorCpu[nextSlot];

    struct NvKmsKapiMemory *newMem = nullptr;
    struct NvKmsKapiSurface *newSurf = nullptr;
    void *newCpu = nullptr;
    if (needAlloc) {
        NvU8 compressible = 0;
        struct NvKmsKapiAllocateMemoryParams memParams {};
        memParams.layout = NvKmsSurfaceMemoryLayoutPitch;
        memParams.type = NVKMS_KAPI_ALLOCATION_TYPE_SCANOUT;
        memParams.size = allocBytes;
        memParams.noDisplayCaching = NV_FALSE;
        memParams.useVideoMemory = NV_TRUE;
        memParams.compressible = &compressible;
        newMem = kapi.allocateMemory(dev, &memParams);
        if (newMem == nullptr) {
            IOFree(staging, stagingBytes);
            return kIOReturnNoMemory;
        }
        if (!kapi.mapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, &newCpu) || newCpu == nullptr) {
            if (kapi.freeMemory != nullptr) {
                kapi.freeMemory(dev, newMem);
            }
            IOFree(staging, stagingBytes);
            return kIOReturnNoMemory;
        }
        struct NvKmsKapiCreateSurfaceParams surfParams {};
        surfParams.planes[0].memory = newMem;
        surfParams.planes[0].offset = 0;
        surfParams.planes[0].pitch = pitchBytes;
        surfParams.width = cursorDim;
        surfParams.height = cursorDim;
        surfParams.format = NvKmsSurfaceMemoryFormatA8R8G8B8;
        surfParams.explicit_layout = NV_TRUE;
        surfParams.layout = NvKmsSurfaceMemoryLayoutPitch;
        newSurf = kapi.createSurface(dev, &surfParams);
        if (newSurf == nullptr) {
            if (kapi.unmapMemory != nullptr) {
                kapi.unmapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, newCpu);
            }
            if (kapi.freeMemory != nullptr) {
                kapi.freeMemory(dev, newMem);
            }
            IOFree(staging, stagingBytes);
            return kIOReturnNoResources;
        }
        slotCpu = newCpu;
    }

    auto *dst = static_cast<uint8_t *>(slotCpu);
    memset(dst, 0, static_cast<size_t>(pitchBytes) * cursorDim);
    for (uint32_t y = 0; y < srcH; ++y) {
        memcpy(dst + (static_cast<size_t>(y) * pitchBytes), staging + (static_cast<size_t>(y) * srcW * 4U), srcW * 4U);
    }
    __asm__ __volatile__("sfence" ::: "memory");
    IOFree(staging, stagingBytes);

    if (needAlloc) {
        head.cursorMem[nextSlot] = newMem;
        head.cursorCpu[nextSlot] = newCpu;
        head.cursorSurf[nextSlot] = newSurf;
    }
    head.requestedCursor.slot = nextSlot;
    head.requestedCursor.valid = true;
    return NVRMOpenRegistry::nvkmsCommitAuxLocked(_adapter, _headIndex, dev);
}

IOReturn NVDADisplayFramebuffer::setCursorState(SInt32 x, SInt32 y, bool visible) {
    if (!_adapter || _headIndex >= _adapter->numHwHeads || !_adapter->displayFlipScratch) {
        return kIOReturnUnsupported;
    }
    NVScopedLock fbGuard(_fbLock);
    NVNvkmsDeviceRef devRef(_adapter);
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!devRef.get() ||
        _adapter->nvkmsKapiDevice != devRef.get() ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }
    auto &cursor = _adapter->heads[_headIndex].requestedCursor;
    cursor.x = clampToS16(x);
    cursor.y = clampToS16(y);
    cursor.visible = visible;
    return NVRMOpenRegistry::nvkmsCommitAuxLocked(_adapter, _headIndex, devRef.get());
}

IOReturn NVDADisplayFramebuffer::registerForInterruptType(
    IOSelect interruptType, IOFBInterruptProc proc, OSObject *target, void *ref, void **interruptRef) {
    if (!proc || !interruptRef) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (interruptType == kIOFBVBLInterruptType) {
        if (!_adapter || _headIndex >= _adapter->numHwHeads) {
            return kIOReturnUnsupported;
        }
        *interruptRef = nullptr;
        // IOFramebuffer and IOAccelDisplayPipe toggle independent subscriptions to one hardware source.
        NVDisplayInterruptSlot *available = nullptr;
        for (auto &slot : _vblIntr) {
            if (!slot.proc) {
                available = &slot;
                break;
            }
        }
        if (!available) {
            return kIOReturnNoResources;
        }
        if (!_vblIntr[0].proc && !_vblIntr[1].proc) {
            const auto &kapi = _adapter->nvkmsKapiTable;
            if (_adapter->info.classes.clsDisplay != NVC570_DISPLAY &&
                kapi.registerVblankIntrCallback &&
                kapi.unregisterVblankIntrCallback) {
                NVNvkmsDeviceRef devRef(_adapter);
                if (auto *dev = devRef.get()) {
                    _vblankHandle =
                        kapi.registerVblankIntrCallback(dev,
                                                        _headIndex,
                                                        &NVDADisplayFramebuffer::nvkmsVblankCallback,
                                                        static_cast<NvU64>(reinterpret_cast<uintptr_t>(this)));
                }
            }
        }
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
        available->type = interruptType;
        available->proc = proc;
        available->target = target;
        available->ref = ref;
        available->enabled = true;
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        const IOReturn rc = syncRmVblankRoutingLocked();
        if (rc != kIOReturnSuccess) {
            clearVblankSlotLocked(*available);
            return rc;
        }
        *interruptRef = available;
        return kIOReturnSuccess;
    }
    if (interruptType == kIOFBConnectInterruptType) {
        _connectIntr.type = interruptType;
        _connectIntr.proc = proc;
        _connectIntr.target = target;
        _connectIntr.ref = ref;
        _connectIntr.enabled = true;
        *interruptRef = &_connectIntr;
        return kIOReturnSuccess;
    }
    return kIOReturnUnsupported;
}

IOReturn NVDADisplayFramebuffer::unregisterInterrupt(void *interruptRef) {
    if (!interruptRef) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    for (auto &slot : _vblIntr) {
        if (interruptRef == &slot && slot.proc) {
            clearVblankSlotLocked(slot);
            if (!_vblIntr[0].proc && !_vblIntr[1].proc) {
                unregisterVblankLocked();
            } else {
                (void)syncRmVblankRoutingLocked();
            }
            return kIOReturnSuccess;
        }
    }
    if (interruptRef == &_connectIntr) {
        _connectIntr.proc = nullptr;
        _connectIntr.target = nullptr;
        _connectIntr.ref = nullptr;
        _connectIntr.enabled = false;
        return kIOReturnSuccess;
    }
    return kIOReturnBadArgument;
}

IOReturn NVDADisplayFramebuffer::setInterruptState(void *interruptRef, UInt32 state) {
    if (!interruptRef) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    for (auto &slot : _vblIntr) {
        if (interruptRef == &slot && slot.proc) {
            const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
            slot.enabled = (state != kDisabledInterruptState);
            IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
            return syncRmVblankRoutingLocked();
        }
    }
    if (interruptRef == &_connectIntr) {
        _connectIntr.enabled = (state != kDisabledInterruptState);
        return kIOReturnSuccess;
    }
    return kIOReturnBadArgument;
}

OSDefineMetaClassAndStructors(NVDC, AppleGraphicsDeviceControl);

NVDC *NVDC::withAdapter(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return nullptr;
    }
    auto *agdc = OSTypeAlloc(NVDC);
    if (agdc == nullptr) {
        return nullptr;
    }
    if (!agdc->init()) {
        agdc->release();
        return nullptr;
    }
    agdc->_adapter = adapter;
    agdc->_controllerEnabled = 1U;
    return agdc;
}

bool NVDC::start(IOService *provider) {
    if (_adapter == nullptr || provider == nullptr) {
        return false;
    }
    setProperty("NeedsPolicyDriver", kOSBooleanFalse);
    return super::start(provider);
}

void NVDC::stop(IOService *provider) {
    super::stop(provider);
    _adapter = nullptr;
}

void NVDC::free() {
    _adapter = nullptr;
    super::free();
}

static void fillAgdcDpLinkConfig(NVRMOpenAdapter *adapter,
                                 NvKmsKapiDisplay displayHandle,
                                 bool connected,
                                 bool active,
                                 bool isDp,
                                 AGDCDPLinkConfig_t *outCfg) {
    memset(outCfg, 0, sizeof(*outCfg));
    outCfg->version = 0x0102U;
    outCfg->maxLinkRate = 0x1EU; // HBR3 (8.1 Gbps)
    outCfg->maxLaneCount = 4U;
    outCfg->maxBpcMask = 0x06U; // 10-bit (0x04) + 12-bit (0x02)
    outCfg->active = active ? 1U : 0U;

    if (!connected || displayHandle == 0 || adapter == nullptr) {
        return;
    }
    if (isDp) {
        int64_t rate10Mhz = 0;
        if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(
                adapter, displayHandle, NV_KMS_DPY_ATTRIBUTE_DISPLAYPORT_LINK_RATE_10MHZ, &rate10Mhz) &&
            rate10Mhz > 0) {
            outCfg->curLinkRate = static_cast<uint8_t>(rate10Mhz / 27LL);
        }
        int64_t linkType = 0;
        if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(
                adapter, displayHandle, NV_KMS_DPY_ATTRIBUTE_DIGITAL_LINK_TYPE, &linkType)) {
            if (linkType == NV_KMS_DPY_ATTRIBUTE_DIGITAL_LINK_TYPE_QUAD) {
                outCfg->curLaneCount = 4U;
            } else if (linkType == NV_KMS_DPY_ATTRIBUTE_DIGITAL_LINK_TYPE_DUAL) {
                outCfg->curLaneCount = 2U;
            } else if (linkType == NV_KMS_DPY_ATTRIBUTE_DIGITAL_LINK_TYPE_SINGLE) {
                outCfg->curLaneCount = 1U;
            }
        }
    }
}

IOReturn NVDC::handleVendorInfo(void *outBuf, unsigned long *outSize) {
    if (outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCVendorInfo_t)) {
        return kIOReturnBadArgument;
    }
    auto *vi = static_cast<AGDCVendorInfo_t *>(outBuf);
    memset(vi, 0, sizeof(*vi));
    vi->version = 0x00030000U;
    strlcpy(vi->name, "NVIDIA", sizeof(vi->name));
    vi->vendorID = 0x10DEU;
    vi->vendorType = 2U;
    *outSize = sizeof(AGDCVendorInfo_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleGPUCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCGPUCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *cap = static_cast<AGDCGPUCapability_t *>(outBuf);
    memset(cap, 0, sizeof(*cap));

    uint64_t portMap = 0ULL;
    uint64_t dpPortMap = 0ULL;
    uint64_t mstPortMap = 0ULL;
    uint64_t nonDpPortMap = 0ULL;
    uint32_t dpCount = 0U;
    uint32_t nonDpCount = 0U;

    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount && i < 63U; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            const uint64_t bit = 1ULL << pe.portId;
            portMap |= bit;
            if (pe.hasDp) {
                dpPortMap |= bit;
                if (!pe.internal) {
                    mstPortMap |= bit;
                }
                dpCount++;
            }
            if (pe.hasNonDp) {
                nonDpPortMap |= bit;
                nonDpCount++;
            }
        }
    }

    cap->portMap = portMap;
    cap->mstPortMap = mstPortMap;
    cap->nonDpPortMap = nonDpPortMap;
    cap->dpPortMap = dpPortMap;
    cap->maxNonDpStreams = (nonDpCount > 0U) ? _adapter->numHwHeads : 0U;
    cap->maxDpStreams = (dpCount > 0U) ? _adapter->numHwHeads : 0U;
    cap->maxMstStreams = (mstPortMap != 0) ? _adapter->numHwHeads : 0U;
    cap->maxTotalStreams = _adapter->numHwHeads;
    cap->fbCount = (_adapter->numHeads <= 8U) ? _adapter->numHeads : 8U;
    cap->gpuProviderPtr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_adapter->pciDevice));
    for (uint32_t h = 0; h < cap->fbCount && h < NVKMS_KAPI_MAX_HEADS; ++h) {
        cap->fbPtrs[h] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_adapter->heads[h].framebuffer));
    }
    *outSize = sizeof(AGDCGPUCapability_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleLinkConfig(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCLinkConfig_t)) {
        return kIOReturnBadArgument;
    }
    auto *lc = static_cast<AGDCLinkConfig_t *>(outBuf);
    const uint32_t fbIndex = lc->fbIndex;
    if (fbIndex >= _adapter->numHeads ||
        fbIndex >= NVKMS_KAPI_MAX_HEADS ||
        _adapter->heads[fbIndex].framebuffer == nullptr) {
        return kIOReturnBadArgument;
    }

    IODisplayModeID modeId = -1;
    uint32_t portId = 0U;
    bool active = false;
    bool isDp = false;
    uint32_t colorBpc = 8U;
    uint16_t encoding = kIOPixelEncodingRGB444;
    bool hdrEnabled = false;
    uint32_t vbe = 0U;
    uint16_t vrrMaxStretch = 0U;
    uint16_t vrrMaxShrink = 0U;
    uint16_t colorimetry = kIOColorimetryNativeRGB;
    uint16_t dynamicRange = kIODynamicRangeSDR;
    struct NvKmsKapiDisplayModeTimings t {};
    const bool online = _adapter->heads[fbIndex].framebuffer->copyAgdcLinkInfo(&modeId,
                                                                               &portId,
                                                                               &active,
                                                                               &isDp,
                                                                               &t,
                                                                               nullptr,
                                                                               &colorBpc,
                                                                               &hdrEnabled,
                                                                               &encoding,
                                                                               &vbe,
                                                                               &vrrMaxStretch,
                                                                               &vrrMaxShrink,
                                                                               &colorimetry,
                                                                               &dynamicRange);

    memset(lc, 0, sizeof(*lc));
    lc->fbIndex = fbIndex;
    // Detailed timing IDs have the sign bit set.
    if (!online || modeId == 0 || modeId == -1 || modeId == NVDADisplayFramebuffer::kOfflineModeId) {
        lc->modeID = -1;
        lc->flags = 0x0AULL;
        lc->streamState = 0x80000000U;
    } else {
        lc->modeID = modeId;
        // Display sleep disables the stream without releasing its port association.
        lc->flags = 0x0DULL | ((active || t.hVisible) ? 0x10ULL : 0ULL);
        lc->pixelClockHz = t.pixelClockHz;
        lc->minPixelClockHz = t.pixelClockHz;
        lc->maxPixelClockHz = t.pixelClockHz;
        lc->hActive = t.hVisible;
        lc->hBlank = (t.hTotal > t.hVisible) ? (t.hTotal - t.hVisible) : 0U;
        lc->hSyncOffset = (t.hSyncStart > t.hVisible) ? (t.hSyncStart - t.hVisible) : 0U;
        lc->hSyncWidth = (t.hSyncEnd > t.hSyncStart) ? (t.hSyncEnd - t.hSyncStart) : 0U;
        lc->vActive = t.vVisible;
        lc->vBlank = (t.vTotal > t.vVisible) ? (t.vTotal - t.vVisible) : 0U;
        lc->vSyncOffset = (t.vSyncStart > t.vVisible) ? (t.vSyncStart - t.vVisible) : 0U;
        lc->vSyncWidth = (t.vSyncEnd > t.vSyncStart) ? (t.vSyncEnd - t.vSyncStart) : 0U;
        lc->verticalBlankingExtension = vbe;
        lc->pixelEncoding = encoding;
        lc->bitsPerColorComponent = colorBpcToMask(colorBpc);
        lc->colorimetry = (colorimetry != 0U) ? colorimetry : (hdrEnabled ? kIOColorimetryBT2100 : kIOColorimetryNativeRGB);
        lc->dynamicRange = (dynamicRange != 0U) ? dynamicRange : (hdrEnabled ? kIODynamicRangeHDR10 : kIODynamicRangeSDR);
        const uint16_t defaultVrrDelta = (vbe > 0xFFFFU) ? 0xFFFFU : static_cast<uint16_t>(vbe);
        lc->verticalBlankingMaxStretchPerFrame = (vrrMaxStretch > 0U) ? vrrMaxStretch : defaultVrrDelta;
        lc->verticalBlankingMaxShrinkPerFrame = (vrrMaxShrink > 0U) ? vrrMaxShrink : defaultVrrDelta;
        lc->streamAddr.port = portId;
        lc->streamAddr.stream = 0U;
        lc->streamState = active ? 1U : 0x80000000U;
    }
    *outSize = sizeof(AGDCLinkConfig_t);
    return kIOReturnSuccess;
}

static inline void writeU32(uint8_t *base, size_t off, uint32_t v) { memcpy(base + off, &v, sizeof(v)); }
static inline void writeU64(uint8_t *base, size_t off, uint64_t v) { memcpy(base + off, &v, sizeof(v)); }

IOReturn NVDC::handleExtendedCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr ||
        outBuf == nullptr ||
        outSize == nullptr ||
        *outSize < sizeof(AGDCFBGetExtendedCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *ext = static_cast<AGDCFBGetExtendedCapability_t *>(outBuf);
    const uint32_t fbIndex = ext->fbIndex;
    const uint32_t capType = ext->capType;
    if (fbIndex >= _adapter->numHeads || fbIndex >= NVKMS_KAPI_MAX_HEADS) {
        return kIOReturnBadArgument;
    }
    memset(ext->entries, 0, sizeof(ext->entries));
    ext->count = 0U;

    const uint32_t maxW = (_adapter->nvkmsResInfo != nullptr && _adapter->nvkmsResInfo->caps.maxWidthInPixels > 0U)
                              ? _adapter->nvkmsResInfo->caps.maxWidthInPixels
                              : 7680U;
    const uint32_t maxH = (_adapter->nvkmsResInfo != nullptr && _adapter->nvkmsResInfo->caps.maxHeightInPixels > 0U)
                              ? _adapter->nvkmsResInfo->caps.maxHeightInPixels
                              : 4320U;
    const uint32_t maxCursor = _adapter->nvkmsResInfo ? _adapter->nvkmsResInfo->caps.maxCursorSizeInPixels : 0U;
    const uint32_t ilutEntries =
        (_adapter->nvkmsResInfo != nullptr &&
         _adapter->nvkmsResInfo->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut.lutEntries > 0U)
            ? _adapter->nvkmsResInfo->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut.lutEntries
            : 1025U;
    const uint32_t olutEntries = (_adapter->nvkmsResInfo != nullptr &&
                                  _adapter->nvkmsResInfo->lutCaps.olut.supported &&
                                  _adapter->nvkmsResInfo->lutCaps.olut.lutEntries > 0U)
                                     ? _adapter->nvkmsResInfo->lutCaps.olut.lutEntries
                                     : 256U;

    // IEEE-754 bit patterns avoid floating-point instructions in kernel mode.
    static constexpr uint32_t kF32Zero = 0x00000000U;
    static constexpr uint32_t kF32One = 0x3F800000U;
    static constexpr uint32_t kF32NegEight = 0xC1000000U; // -8.0f (S3.16 hardware CSC min)
    static constexpr uint32_t kF32PosMaxCsc = 0x40FFF000U; // +7.998046875f (within S3.16 hardware CSC max)
    static constexpr uint32_t kFmtMaskAll = 0x01070007U; // 8b + 10b + 16F

    switch (capType) {
    case kAGDCExtCapPlaneScaler: {
        ext->count = 1U;
        uint8_t *e = ext->entries[0];
        writeU64(e, 0x00, 0x80004ULL);
        writeU64(e, 0x1C, 3ULL);  // src sub-entries count
        writeU64(e, 0x1A4, 1ULL); // dst sub-entries count

        const uint32_t srcMasks[3] {0x00050005U, 0x00020002U, 0x01000000U};
        for (uint32_t i = 0; i < 3U; ++i) {
            uint8_t *s = e + 0x24 + (i * 0x20U);
            writeU32(s, 0x00, 16U);
            writeU32(s, 0x04, 16U);
            writeU32(s, 0x08, maxH);
            writeU32(s, 0x0C, maxW);
            writeU32(s, 0x10, srcMasks[i]);
            writeU32(s, 0x14, 0x4U); // scaling supported
        }
        uint8_t *d = e + 0x1AC;
        writeU32(d, 0x00, 16U);
        writeU32(d, 0x04, 16U);
        writeU32(d, 0x08, maxH);
        writeU32(d, 0x0C, maxW);
        writeU32(d, 0x10, kFmtMaskAll);
        writeU32(d, 0x14, 0x4U);
        break;
    }

    case kAGDCExtCapCSC: {
        ext->count = 1U;
        uint8_t *e = ext->entries[0];
        writeU32(e, 0x00, 0x80005U);
        writeU64(e, 0x04, 1ULL);
        writeU64(e, 0x0C, 0x800000000ULL);
        writeU32(e, 0x20, kFmtMaskAll);
        writeU32(e, 0x24, kF32NegEight);
        writeU32(e, 0x28, kF32PosMaxCsc);
        break;
    }

    case kAGDCExtCapGamma: {
        ext->count = 1U;
        uint8_t *e0 = ext->entries[0];
        writeU32(e0, 0x00, 0x88005U);
        writeU64(e0, 0x04, 1ULL);
        // Bit 9 (0x200) at +0x10 advertises 16-bit uniform OLUT precision matching EVO3/EVO4 UNORM16 OLUT.
        writeU64(e0, 0x0C, 0x20000000000ULL);
        writeU32(e0, 0x20, kF32Zero);
        writeU32(e0, 0x24, kF32One);
        writeU64(e0, 0x28, olutEntries);
        break;
    }

    case kAGDCExtCapDegamma: {
        ext->count = 1U;
        uint8_t *e = ext->entries[0];
        writeU32(e, 0x00, 0x88005U);
        writeU64(e, 0x04, 1ULL);
        writeU32(e, 0x10, 0x08U);
        writeU32(e, 0x20, kF32Zero);
        writeU32(e, 0x24, kF32One);
        writeU64(e, 0x28, ilutEntries);
        break;
    }

    case kAGDCExtCapCursor: {
        if (!maxCursor) {
            break;
        }
        ext->count = 1U;
        uint8_t *e = ext->entries[0];
        writeU32(e, 0x00, 0xE5U);
        writeU32(e, 0x14, maxCursor);
        writeU32(e, 0x18, maxCursor);
        break;
    }

    default:
        return kIOReturnUnsupported;
    }

    *outSize = sizeof(AGDCFBGetExtendedCapability_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handlePortStatus(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCPortStatus_t)) {
        return kIOReturnBadArgument;
    }
    auto *ps = static_cast<AGDCPortStatus_t *>(outBuf);
    ps->status = 0U;
    bool found = false;
    bool connected = false;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            if (_adapter->physicalPorts[i].portId == ps->addr.port) {
                found = true;
                connected = _adapter->physicalPorts[i].connected;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    ps->status = connected ? 1U : 0U;
    *outSize = sizeof(AGDCPortStatus_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleCallbackCapabilities(void *outBuf, unsigned long *outSize) {
    if (outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCCallbackCapabilityFlags_t)) {
        return kIOReturnBadArgument;
    }
    auto *cb = static_cast<AGDCCallbackCapabilityFlags_t *>(outBuf);
    cb->flags = 0x1FU;
    *outSize = sizeof(AGDCCallbackCapabilityFlags_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handlePortEnableStatus(void *inOutBuf, unsigned long *inOutSize, bool isSet) {
    if (_adapter == nullptr || inOutBuf == nullptr || inOutSize == nullptr || *inOutSize < sizeof(AGDCPortEnable_t)) {
        return kIOReturnBadArgument;
    }
    auto *pe = static_cast<AGDCPortEnable_t *>(inOutBuf);
    bool found = false;
    bool connected = false;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            if (_adapter->physicalPorts[i].portId == pe->addr.port) {
                found = true;
                connected = _adapter->physicalPorts[i].connected;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    if (!isSet) {
        pe->enabled = connected ? 1U : 0U;
        *inOutSize = sizeof(AGDCPortEnable_t);
    }
    return kIOReturnSuccess;
}

IOReturn NVDC::handlePortCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCPortCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *pc = static_cast<AGDCPortCapability_t *>(outBuf);
    const AGDCStreamAddress_t addr = pc->addr;
    memset(pc, 0, sizeof(*pc));
    pc->addr = addr;
    bool found = false;
    bool hasDp = false;
    bool internal = false;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            if (pe.portId == addr.port) {
                found = true;
                hasDp = pe.connected ? (pe.activeSignalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP) : pe.hasDp;
                internal = pe.internal;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    if (internal) {
        pc->flags = hasDp ? 3U : 0U;
    } else if (hasDp) {
        pc->flags = 0x0003141BU;
        pc->flags2 = 0U;
    } else {
        pc->flags = 0x01000000U;
        pc->flags2 = 0x0000000DU;
    }
    *outSize = sizeof(AGDCPortCapability_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handlePortEnabledFeature(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCPortEnabledFeature_t)) {
        return kIOReturnBadArgument;
    }
    auto *pf = static_cast<AGDCPortEnabledFeature_t *>(outBuf);
    const AGDCStreamAddress_t addr = pf->addr;
    memset(pf, 0, sizeof(*pf));
    pf->addr = addr;

    bool found = false;
    bool connected = false;
    int32_t boundHead = -1;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            if (pe.portId == addr.port) {
                found = true;
                connected = pe.connected;
                boundHead = pe.boundHead;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    bool modeActive = false;
    if (connected && boundHead >= 0 && static_cast<uint32_t>(boundHead) < NVKMS_KAPI_MAX_HEADS) {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        const NVRMHeadDisplayState &head = _adapter->heads[boundHead];
        modeActive = head.modeActive && !head.dpmsOff;
    }
    pf->featureFlags = (connected && modeActive) ? 1U : 0U;
    *outSize = sizeof(AGDCPortEnabledFeature_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleDPStreamConfig(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCDPStreamConfig_t)) {
        return kIOReturnBadArgument;
    }
    auto *cfg = static_cast<AGDCDPStreamConfig_t *>(outBuf);
    bool found = false;
    bool connected = false;
    bool isDp = false;
    NvKmsKapiDisplay dpy = 0;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            if (pe.portId == cfg->addr.port) {
                found = true;
                connected = pe.connected;
                isDp = (pe.activeSignalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP);
                dpy = pe.connectedDisplay;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    bool active = false;
    if (connected && dpy != 0) {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        for (uint32_t h = 0; h < _adapter->numHwHeads; ++h) {
            const auto &head = _adapter->heads[h];
            if (head.modeActive && !head.dpmsOff && head.activeDisplay == dpy) {
                active = true;
                break;
            }
        }
    }
    fillAgdcDpLinkConfig(_adapter, dpy, connected, active, isDp, &cfg->link);
    *outSize = sizeof(AGDCDPStreamConfig_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleFBDPLinkConfig(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCFBDPLinkConfig_t)) {
        return kIOReturnBadArgument;
    }
    auto *cfg = static_cast<AGDCFBDPLinkConfig_t *>(outBuf);
    if (cfg->fbIndex >= _adapter->numHeads ||
        cfg->fbIndex >= NVKMS_KAPI_MAX_HEADS ||
        _adapter->heads[cfg->fbIndex].framebuffer == nullptr) {
        return kIOReturnBadArgument;
    }
    NVDADisplayFramebuffer *fb = _adapter->heads[cfg->fbIndex].framebuffer;
    IODisplayModeID modeId = -1;
    uint32_t portId = 0U;
    bool active = false;
    bool isDp = false;
    NvKmsKapiDisplay displayHandle = 0;
    const bool online = fb->copyAgdcLinkInfo(&modeId, &portId, &active, &isDp, nullptr, &displayHandle);
    fillAgdcDpLinkConfig(_adapter, displayHandle, online, active, isDp, &cfg->link);
    *outSize = sizeof(AGDCFBDPLinkConfig_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleSDPPacket(void *inOutBuf, unsigned long bufSize) {
    if (_adapter == nullptr || inOutBuf == nullptr || bufSize < sizeof(AGDCFBSDPPacket_t)) {
        return kIOReturnBadArgument;
    }
    const auto *sdp = static_cast<const AGDCFBSDPPacket_t *>(inOutBuf);
    if (sdp->fbIndex >= _adapter->numHeads ||
        sdp->fbIndex >= NVKMS_KAPI_MAX_HEADS ||
        _adapter->heads[sdp->fbIndex].framebuffer == nullptr) {
        return kIOReturnBadArgument;
    }
    // The EDR packet carries backlight and reference-white controls, not CTA HDR metadata.
    return kIOReturnUnsupported;
}

IOReturn NVDC::handleVrrCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCVrrCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *vrr = static_cast<AGDCVrrCapability_t *>(outBuf);
    memset(vrr, 0, sizeof(*vrr));
    for (uint32_t h = 0; h < _adapter->numHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
        NVDADisplayFramebuffer *fb = _adapter->heads[h].framebuffer;
        if (fb != nullptr && fb->isDisplayConnected() && fb->isVrrSupported()) {
            vrr->vrrCapFlags = 1U;
            break;
        }
    }
    *outSize = sizeof(AGDCVrrCapability_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleStreamAssociate(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCStreamAssociate_t)) {
        return kIOReturnBadArgument;
    }
    auto *sa = static_cast<AGDCStreamAssociate_t *>(outBuf);
    if (sa->fbIndex >= _adapter->numHeads ||
        sa->fbIndex >= NVKMS_KAPI_MAX_HEADS ||
        _adapter->heads[sa->fbIndex].framebuffer == nullptr) {
        return kIOReturnBadArgument;
    }
    uint32_t portId = 0U;
    (void)_adapter->heads[sa->fbIndex].framebuffer->copyAgdcLinkInfo(nullptr, &portId, nullptr, nullptr, nullptr);
    sa->addr.port = portId;
    sa->addr.stream = 0U;
    *outSize = sizeof(AGDCStreamAssociate_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleStreamGetEDID(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCStreamGetEDID_t)) {
        return kIOReturnBadArgument;
    }
    auto *req = static_cast<AGDCStreamGetEDID_t *>(outBuf);
    memset(req->edid, 0, sizeof(req->edid));
    req->status = 1U;

    bool portFound = false;
    NVDADisplayFramebuffer *fb = nullptr;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            if (pe.portId == req->addr.port) {
                portFound = true;
                if (pe.boundHead >= 0 && static_cast<uint32_t>(pe.boundHead) < NVKMS_KAPI_MAX_HEADS) {
                    fb = _adapter->heads[pe.boundHead].framebuffer;
                }
                break;
            }
        }
    }
    if (!portFound) {
        return kIOReturnBadArgument;
    }
    if (fb != nullptr && fb->copyEdidBlock(req->blockIndex, req->edid)) {
        req->status = 0U;
    }
    *outSize = sizeof(AGDCStreamGetEDID_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleStreamState(void *inOutBuf, unsigned long *inOutSize, bool isSet) {
    if (_adapter == nullptr ||
        inOutBuf == nullptr ||
        inOutSize == nullptr ||
        *inOutSize < sizeof(AGDCStreamSetState_t)) {
        return kIOReturnBadArgument;
    }
    auto *ss = static_cast<AGDCStreamSetState_t *>(inOutBuf);
    bool found = false;
    bool connected = false;
    int32_t boundHead = -1;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            if (pe.portId == ss->addr.port) {
                found = true;
                connected = pe.connected;
                boundHead = pe.boundHead;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    if (!isSet) {
        bool modeActive = false;
        if (connected && boundHead >= 0 && static_cast<uint32_t>(boundHead) < NVKMS_KAPI_MAX_HEADS) {
            NVScopedLock flipGuard(_adapter->displayFlipLock);
            const NVRMHeadDisplayState &head = _adapter->heads[boundHead];
            modeActive = head.modeActive && !head.dpmsOff;
        }
        ss->state = (connected && modeActive) ? 1U : 0U;
        *inOutSize = sizeof(AGDCStreamSetState_t);
    }
    return kIOReturnSuccess;
}

IOReturn NVDC::vendor_doDeviceAttribute(uint32_t attribute,
                                        unsigned long *inBuf,
                                        unsigned long inSize,
                                        unsigned long *outBuf,
                                        unsigned long *outSize,
                                        IOExternalMethodArguments *args) {
    (void)args;
    if (_adapter == nullptr) {
        return kIOReturnNotReady;
    }

    // Copy input buffer into output buffer for bidirectional commands.
    if (inBuf != nullptr &&
        outBuf != nullptr &&
        inBuf != outBuf &&
        outSize != nullptr &&
        inSize > 0UL &&
        inSize <= *outSize) {
        memcpy(outBuf, inBuf, inSize);
    }

    switch (attribute) {
    case kAGDCVendorInfo:
        return handleVendorInfo(outBuf, outSize);

    case kAGDCVendorControllerEnable:
        if (inBuf != nullptr && inSize >= sizeof(uint32_t)) {
            uint32_t val = 0U;
            memcpy(&val, inBuf, sizeof(val));
            _controllerEnabled = val;
        }
        if (outBuf != nullptr && outSize != nullptr && *outSize >= sizeof(uint32_t)) {
            memcpy(outBuf, &_controllerEnabled, sizeof(_controllerEnabled));
            *outSize = sizeof(uint32_t);
        }
        return kIOReturnSuccess;

    case kAGDCGPUCapability:
        return handleGPUCapability(outBuf, outSize);

    case kAGDCLinkConfig:
        return handleLinkConfig(outBuf, outSize);

    case kAGDCFBGetExtendedCapability:
        return handleExtendedCapability(outBuf, outSize);

    case kAGDCPortStatus:
        return handlePortStatus(outBuf, outSize);

    case kAGDCCallbackCapabilities:
        return handleCallbackCapabilities(outBuf, outSize);

    case kAGDCPortEnableStatus: {
        const bool isSet = (outBuf == nullptr || outSize == nullptr || *outSize == 0UL);
        unsigned long localSize = inSize;
        return handlePortEnableStatus(isSet ? inBuf : outBuf, isSet ? &localSize : outSize, isSet);
    }

    case kAGDCPortCapability:
        return handlePortCapability(outBuf, outSize);

    case kAGDCPortEnabledFeature:
        return handlePortEnabledFeature(outBuf, outSize);

    case kAGDCDPStreamConfig:
        return handleDPStreamConfig(outBuf, outSize);

    case kAGDCFBDPLinkConfig:
        return handleFBDPLinkConfig(outBuf, outSize);

    case kAGDCFBSDPPacket:
        return handleSDPPacket((outBuf != nullptr) ? outBuf : inBuf,
                               (outBuf != nullptr && outSize != nullptr) ? *outSize : inSize);

    case kAGDCVrrCapability:
        return handleVrrCapability(outBuf, outSize);

    case kAGDCStreamAssociate:
    case kAGDCStreamAssociation: {
        if (outBuf == nullptr || outSize == nullptr || *outSize == 0UL) {
            if (inBuf == nullptr || inSize < sizeof(AGDCStreamAssociate_t)) {
                return kIOReturnBadArgument;
            }
            const auto *sa = reinterpret_cast<const AGDCStreamAssociate_t *>(inBuf);
            if (sa->fbIndex >= _adapter->numHeads ||
                sa->fbIndex >= NVKMS_KAPI_MAX_HEADS ||
                _adapter->heads[sa->fbIndex].framebuffer == nullptr) {
                return kIOReturnBadArgument;
            }
            return kIOReturnSuccess;
        }
        return handleStreamAssociate(outBuf, outSize);
    }

    case kAGDCStreamGetEDID:
        return handleStreamGetEDID(outBuf, outSize);

    case kAGDCStreamState: {
        const bool isSet = (outBuf == nullptr || outSize == nullptr || *outSize == 0UL);
        unsigned long localSize = inSize;
        return handleStreamState(isSet ? inBuf : outBuf, isSet ? &localSize : outSize, isSet);
    }

    default:
        return kIOReturnUnsupported;
    }
}

static void throttleDdcGapLocked(uint64_t *lastOpNs, uint64_t minGapNs) {
    uint64_t nowAbs = 0ULL;
    uint64_t nowNs = 0ULL;
    clock_get_uptime(&nowAbs);
    absolutetime_to_nanoseconds(nowAbs, &nowNs);
    if (*lastOpNs != 0ULL && nowNs > *lastOpNs) {
        const uint64_t elapsedNs = nowNs - *lastOpNs;
        if (elapsedNs < minGapNs) {
            IOSleep(static_cast<unsigned int>((minGapNs - elapsedNs + 999999ULL) / 1000000ULL));
        }
    }
}

static void recordDdcOpLocked(uint64_t *lastOpNs) {
    uint64_t nowAbs = 0ULL;
    clock_get_uptime(&nowAbs);
    absolutetime_to_nanoseconds(nowAbs, lastOpNs);
}

bool NVDADisplayFramebuffer::ddcGetVcpFeature(uint8_t vcpCode, uint16_t *outCurrent, uint16_t *outMax) {
    if (outCurrent == nullptr || outMax == nullptr || _ddcLock == nullptr) {
        return false;
    }
    *outCurrent = 0U;
    *outMax = 0U;
    if (!isDisplayConnected()) {
        return false;
    }

    NVScopedLock ddcGuard(_ddcLock);
    static constexpr uint64_t kMinDdcOpGapNs = 50ULL * 1000000ULL;
    for (uint32_t attempt = 0U; attempt < 3U; ++attempt) {
        throttleDdcGapLocked(&_lastDdcOpNs, kMinDdcOpGapNs);

        uint8_t cmd[5] {
            0x51U,
            0x82U,
            0x01U,
            vcpCode,
            static_cast<uint8_t>(0x6EU ^ 0x51U ^ 0x82U ^ 0x01U ^ vcpCode),
        };
        uint8_t rep[16] {};
        IOI2CRequest req {};
        req.sendTransactionType = kIOI2CSimpleTransactionType;
        req.sendAddress = 0x6EU;
        req.sendBuffer = reinterpret_cast<vm_address_t>(cmd);
        req.sendBytes = sizeof(cmd);
        req.replyTransactionType = kIOI2CDDCciReplyTransactionType;
        req.replyAddress = 0x6FU;
        req.replyBuffer = reinterpret_cast<vm_address_t>(rep);
        req.replyBytes = 12U;
        nanoseconds_to_absolutetime(50ULL * 1000000ULL, &req.minReplyDelay);

        const IOReturn rc = doI2CRequest(0U, nullptr, &req);
        recordDdcOpLocked(&_lastDdcOpNs);
        if (rc == kIOReturnSuccess && req.replyBytes >= 11U && rep[0] == 0x6EU && (rep[1] & 0x80U) != 0U) {
            const uint32_t payloadLen = static_cast<uint32_t>(rep[1] & 0x7FU);
            if (payloadLen >= 8U && payloadLen + 3U <= req.replyBytes && payloadLen + 3U <= sizeof(rep) &&
                rep[2] == 0x02U && rep[3] == 0x00U && rep[4] == vcpCode) {
                uint8_t chk = 0x50U;
                for (uint32_t i = 0U; i < payloadLen + 2U; ++i) {
                    chk ^= rep[i];
                }
                if (chk == rep[payloadLen + 2U]) {
                    const uint16_t maxVal = static_cast<uint16_t>((static_cast<uint16_t>(rep[6]) << 8) | rep[7]);
                    const uint16_t curVal = static_cast<uint16_t>((static_cast<uint16_t>(rep[8]) << 8) | rep[9]);
                    if (maxVal > 0U) {
                        *outMax = maxVal;
                        *outCurrent = (curVal <= maxVal) ? curVal : maxVal;
                        return true;
                    }
                }
            }
        }
        if (attempt == 2U) {
            NVRM_DBG("head[%u]: ddcGetVcp(0x%02x) failed rc=0x%x replyBytes=%u rep=%02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x",
                     _headIndex,
                     vcpCode,
                     rc,
                     req.replyBytes,
                     rep[0], rep[1], rep[2], rep[3], rep[4], rep[5], rep[6], rep[7], rep[8], rep[9], rep[10]);
        } else {
            IOSleep(60);
        }
    }
    return false;
}

bool NVDADisplayFramebuffer::ddcSetVcpFeature(uint8_t vcpCode, uint16_t value) {
    if (_ddcLock == nullptr || !isDisplayConnected()) {
        return false;
    }

    NVScopedLock ddcGuard(_ddcLock);
    // VESA DDC/CI requires >= 50ms between consecutive DDC/CI commands.
    static constexpr uint64_t kMinDdcOpGapNs = 50ULL * 1000000ULL;
    throttleDdcGapLocked(&_lastDdcOpNs, kMinDdcOpGapNs);

    const uint8_t hi = static_cast<uint8_t>((value >> 8) & 0xFFU);
    const uint8_t lo = static_cast<uint8_t>(value & 0xFFU);
    uint8_t cmd[7] {
        0x51U,
        0x84U,
        0x03U,
        vcpCode,
        hi,
        lo,
        static_cast<uint8_t>(0x6EU ^ 0x51U ^ 0x84U ^ 0x03U ^ vcpCode ^ hi ^ lo),
    };

    for (uint32_t attempt = 0U; attempt < 2U; ++attempt) {
        IOI2CRequest req {};
        req.sendTransactionType = kIOI2CSimpleTransactionType;
        req.sendAddress = 0x6EU;
        req.sendBuffer = reinterpret_cast<vm_address_t>(cmd);
        req.sendBytes = sizeof(cmd);
        req.replyTransactionType = kIOI2CNoTransactionType;

        const IOReturn rc = doI2CRequest(0U, nullptr, &req);
        recordDdcOpLocked(&_lastDdcOpNs);
        if (rc == kIOReturnSuccess) {
            return true;
        }
        if (attempt == 0U) {
            IOSleep(50);
        }
    }
    return false;
}

OSDefineMetaClassAndStructors(NVDisplayParameterHandler, IODisplayParameterHandler);

NVDisplayParameterHandler *NVDisplayParameterHandler::withFramebuffer(NVDADisplayFramebuffer *fb) {
    if (fb == nullptr) {
        return nullptr;
    }
    auto *handler = OSTypeAlloc(NVDisplayParameterHandler);
    if (handler == nullptr) {
        return nullptr;
    }
    if (!handler->init()) {
        handler->release();
        return nullptr;
    }
    handler->_lock = IOLockAlloc();
    handler->_paramsKey = OSSymbol::withCStringNoCopy(kIODisplayParametersKey);
    handler->_brightnessKey = OSSymbol::withCStringNoCopy(kIODisplayBrightnessKey);
    handler->_linearBrightnessKey = OSSymbol::withCStringNoCopy(kIODisplayLinearBrightnessKey);
    handler->_commitKey = OSSymbol::withCStringNoCopy(kIODisplayParametersCommitKey);
    handler->_capStringKey = OSSymbol::withCStringNoCopy(kIODisplayCapabilityStringKey);
    if (handler->_lock == nullptr || handler->_paramsKey == nullptr || handler->_brightnessKey == nullptr ||
        handler->_linearBrightnessKey == nullptr || handler->_commitKey == nullptr ||
        handler->_capStringKey == nullptr) {
        handler->release();
        return nullptr;
    }
    handler->_fb = fb;
    return handler;
}

void NVDisplayParameterHandler::detachFramebuffer() {
    IODisplay *oldDisplay = nullptr;
    if (_lock != nullptr) {
        NVScopedLock guard(_lock);
        ++_generation;
        _fb = nullptr;
        oldDisplay = _display;
        _display = nullptr;
        _brightnessSupported = false;
        _probeAttempts = 0U;
    }
    OSSafeReleaseNULL(oldDisplay);
}

void NVDisplayParameterHandler::resetForDisplayChange() {
    IODisplay *oldDisplay = nullptr;
    if (_lock != nullptr) {
        NVScopedLock guard(_lock);
        ++_generation;
        oldDisplay = _display;
        _display = nullptr;
        _brightnessSupported = false;
        _probeAttempts = 0U;
        _maxBrightness = 100U;
        _currentBrightness = 0U;
    }
    OSSafeReleaseNULL(oldDisplay);
}

void NVDisplayParameterHandler::stop(IOService *provider) {
    detachFramebuffer();
    super::stop(provider);
}

void NVDisplayParameterHandler::free() {
    detachFramebuffer();
    if (_lock != nullptr) {
        IOLockFree(_lock);
        _lock = nullptr;
    }
    OSSafeReleaseNULL(_paramsKey);
    OSSafeReleaseNULL(_brightnessKey);
    OSSafeReleaseNULL(_linearBrightnessKey);
    OSSafeReleaseNULL(_commitKey);
    OSSafeReleaseNULL(_capStringKey);
    _fb = nullptr;
    _display = nullptr;
    super::free();
}

static bool dataContainsAscii(const OSData *data, const char *needle) {
    if (data == nullptr || needle == nullptr) {
        return false;
    }
    const size_t nlen = strlen(needle);
    const size_t dlen = data->getLength();
    if (nlen == 0 || dlen < nlen) {
        return false;
    }
    const auto *bytes = static_cast<const char *>(data->getBytesNoCopy());
    if (bytes == nullptr) {
        return false;
    }
    for (size_t i = 0; i + nlen <= dlen; ++i) {
        if (memcmp(bytes + i, needle, nlen) == 0) {
            return true;
        }
    }
    return false;
}

static bool publishDisplayBrightness(IODisplay *display,
                                     const OSSymbol *paramsKey,
                                     const OSSymbol *brightnessKey,
                                     const OSSymbol *linearBrightnessKey,
                                     const OSSymbol *commitKey,
                                     const OSSymbol *capStringKey,
                                     uint16_t curVal,
                                     uint16_t maxVal) {
    if (display == nullptr || paramsKey == nullptr || brightnessKey == nullptr || linearBrightnessKey == nullptr ||
        commitKey == nullptr || capStringKey == nullptr || maxVal == 0U) {
        return false;
    }

    // CoreBrightness (DSIICDevice::setEDMStatus) requires "model(EDM)" in IODisplayCapabilityString
    // so the System Settings / Control Center brightness slider routes writes through
    // IODisplaySetIntegerParameter -> NVDisplayParameterHandler::doIntegerSet (DDC/CI VCP 0x10).
    OSObject *capObj = display->copyProperty(capStringKey);
    const auto *existingCap = OSDynamicCast(OSData, capObj);
    const bool hasEdmCap = dataContainsAscii(existingCap, "model(EDM)");
    if (!hasEdmCap) {
        static constexpr char kEdmCapString[] = "(prot(monitor)type(lcd)model(EDM)cmds(01 02 03)vcp(10))";
        static constexpr char kModelEdm[] = "model(EDM)";
        OSData *capData = nullptr;
        if (existingCap != nullptr && existingCap->getLength() >= 2U && existingCap->getLength() <= 2048U) {
            const auto *raw = static_cast<const char *>(existingCap->getBytesNoCopy());
            unsigned int len = existingCap->getLength();
            while (len > 0U && raw[len - 1U] == '\0') {
                --len;
            }
            if (len >= 2U && raw[0] == '(' && raw[len - 1U] == ')') {
                capData = OSData::withCapacity(len + static_cast<unsigned int>(sizeof(kModelEdm)));
                if (capData != nullptr) {
                    capData->appendBytes(raw, len - 1U);
                    capData->appendBytes(kModelEdm, static_cast<unsigned int>(sizeof(kModelEdm) - 1U));
                    const char closeParen = ')';
                    capData->appendBytes(&closeParen, 1U);
                }
            }
        }
        if (capData == nullptr) {
            capData = OSData::withBytes(kEdmCapString, static_cast<unsigned int>(sizeof(kEdmCapString) - 1U));
        }
        if (capData != nullptr) {
            (void)display->setProperty(capStringKey, capData);
            capData->release();
        }
    }
    OSSafeReleaseNULL(capObj);

    OSObject *existingObj = display->copyProperty(paramsKey);
    auto *existing = OSDynamicCast(OSDictionary, existingObj);
    // Always construct a fresh mutable OSDictionary before calling setProperty;
    // dictionaries already stored in the IORegistry are marked kImmutable on macOS 13+.
    OSDictionary *nextParams = existing ? OSDictionary::withDictionary(existing, existing->getCount() + 4U)
                                        : OSDictionary::withCapacity(6U);
    OSSafeReleaseNULL(existingObj);
    if (nextParams == nullptr) {
        return false;
    }
    nextParams->removeObject(brightnessKey);
    IODisplay::addParameter(nextParams, brightnessKey, 0, static_cast<SInt32>(maxVal));
    IODisplay::setParameter(nextParams, brightnessKey, static_cast<SInt32>(curVal));

    nextParams->removeObject(linearBrightnessKey);
    IODisplay::addParameter(nextParams, linearBrightnessKey, 0, static_cast<SInt32>(maxVal));
    IODisplay::setParameter(nextParams, linearBrightnessKey, static_cast<SInt32>(curVal));

    if (nextParams->getObject(commitKey) == nullptr) {
        IODisplay::addParameter(nextParams, commitKey, 0, 1);
    }

    const bool ok = display->setProperty(paramsKey, nextParams);
    nextParams->release();
    return ok;
}

bool NVDisplayParameterHandler::setDisplay(IODisplay *display) {
    NVDADisplayFramebuffer *fb = nullptr;
    IODisplay *oldDisplay = nullptr;
    uint32_t gen = 0U;
    {
        if (_lock == nullptr) {
            return false;
        }
        NVScopedLock guard(_lock);
        ++_generation;
        gen = _generation;
        oldDisplay = _display;
        _display = nullptr;
        _brightnessSupported = false;
        _probeAttempts = 0U;
        if (display == nullptr) {
            guard.unlock();
            OSSafeReleaseNULL(oldDisplay);
            return true;
        }
        fb = _fb;
        if (fb == nullptr) {
            guard.unlock();
            OSSafeReleaseNULL(oldDisplay);
            return false;
        }
        fb->retain();
        display->retain();
    }
    OSSafeReleaseNULL(oldDisplay);

    IODisplayConnect *conn = display->getConnection();
    if (conn == nullptr || conn->getFramebuffer() != fb || fb->isInternalDisplay()) {
        display->release();
        fb->release();
        return false;
    }

    uint16_t curVal = 0U;
    uint16_t maxVal = 0U;
    const bool ok = fb->ddcGetVcpFeature(0x10U, &curVal, &maxVal);
    if (!ok || maxVal == 0U) {
        // Store retained display so refreshBrightness() can retry once DP link training / first modeset completes.
        bool committed = false;
        {
            NVScopedLock guard(_lock);
            if (_fb == fb && _generation == gen) {
                _display = display; // transfer retain
                _brightnessSupported = false;
                _probeAttempts = 1U;
                committed = true;
            }
        }
        if (!committed) {
            display->release();
        }
        fb->release();
        return committed;
    }

    {
        NVScopedLock guard(_lock);
        if (_fb != fb || _generation != gen) {
            guard.unlock();
            display->release();
            fb->release();
            return false;
        }
    }

    if (!publishDisplayBrightness(
            display, _paramsKey, _brightnessKey, _linearBrightnessKey, _commitKey, _capStringKey, curVal, maxVal)) {
        display->release();
        fb->release();
        return false;
    }

    bool committed = false;
    {
        NVScopedLock guard(_lock);
        if (_fb == fb && _generation == gen) {
            _display = display; // transfer retain
            _brightnessSupported = true;
            _probeAttempts = 1U;
            _maxBrightness = maxVal;
            _currentBrightness = curVal;
            committed = true;
        }
    }
    if (!committed) {
        display->release();
        fb->release();
        return false;
    }

    NVRM_LOG("head[%u]: DDC/CI brightness enabled (%u/%u)", fb->getHeadIndex(), curVal, maxVal);
    fb->release();
    return true;
}

void NVDisplayParameterHandler::refreshBrightness() {
    if (_lock == nullptr) {
        return;
    }
    NVDADisplayFramebuffer *fb = nullptr;
    IODisplay *display = nullptr;
    bool alreadySupported = false;
    uint32_t gen = 0U;
    uint16_t cachedCur = 0U;
    uint16_t cachedMax = 0U;
    {
        NVScopedLock guard(_lock);
        if (_fb == nullptr || _display == nullptr) {
            return;
        }
        alreadySupported = _brightnessSupported;
        if (!alreadySupported) {
            if (_probeAttempts >= 2U) {
                return;
            }
            ++_probeAttempts;
        }
        gen = _generation;
        cachedCur = _currentBrightness;
        cachedMax = _maxBrightness;
        fb = _fb;
        display = _display;
        fb->retain();
        display->retain();
    }
    if (fb->isInternalDisplay()) {
        display->release();
        fb->release();
        return;
    }
    if (alreadySupported) {
        // Ensure IODisplay::start() did not overwrite IODisplayParameters or capability string after setDisplay().
        OSObject *paramsObj = display->copyProperty(_paramsKey);
        auto *params = OSDynamicCast(OSDictionary, paramsObj);
        OSObject *capObj = display->copyProperty(_capStringKey);
        const auto *capData = OSDynamicCast(OSData, capObj);
        const bool missing = (params == nullptr || params->getObject(_brightnessKey) == nullptr ||
                              params->getObject(_linearBrightnessKey) == nullptr ||
                              !dataContainsAscii(capData, "model(EDM)"));
        OSSafeReleaseNULL(capObj);
        OSSafeReleaseNULL(paramsObj);
        if (missing && cachedMax > 0U) {
            bool stillCurrent = false;
            {
                NVScopedLock guard(_lock);
                stillCurrent = (_fb == fb && _display == display && _generation == gen && _brightnessSupported);
            }
            if (stillCurrent && publishDisplayBrightness(display,
                                                         _paramsKey,
                                                         _brightnessKey,
                                                         _linearBrightnessKey,
                                                         _commitKey,
                                                         _capStringKey,
                                                         cachedCur,
                                                         cachedMax)) {
                NVRM_DBG("head[%u]: DDC/CI brightness re-published after modeset (%u/%u)",
                         fb->getHeadIndex(),
                         cachedCur,
                         cachedMax);
            }
        }
        display->release();
        fb->release();
        return;
    }
    uint16_t curVal = 0U;
    uint16_t maxVal = 0U;
    if (fb->ddcGetVcpFeature(0x10U, &curVal, &maxVal) && maxVal > 0U) {
        bool stillCurrent = false;
        {
            NVScopedLock guard(_lock);
            stillCurrent = (_fb == fb && _display == display && _generation == gen);
        }
        if (stillCurrent &&
            publishDisplayBrightness(
                display, _paramsKey, _brightnessKey, _linearBrightnessKey, _commitKey, _capStringKey, curVal, maxVal)) {
            bool committed = false;
            {
                NVScopedLock guard(_lock);
                if (_fb == fb && _display == display && _generation == gen) {
                    _brightnessSupported = true;
                    _maxBrightness = maxVal;
                    _currentBrightness = curVal;
                    committed = true;
                }
            }
            if (committed) {
                NVRM_LOG("head[%u]: DDC/CI brightness enabled after modeset (%u/%u)",
                         fb->getHeadIndex(),
                         curVal,
                         maxVal);
            }
        }
    }
    display->release();
    fb->release();
}

bool NVDisplayParameterHandler::doIntegerSet(OSDictionary *params, const OSSymbol *paramName, UInt32 value) {
    (void)params;
    if (paramName == nullptr || _lock == nullptr) {
        return false;
    }
    if (paramName == _commitKey || paramName->isEqualTo(kIODisplayParametersCommitKey)) {
        NVScopedLock guard(_lock);
        return _brightnessSupported;
    }
    const bool isBrightness = (paramName == _brightnessKey || paramName == _linearBrightnessKey ||
                               paramName->isEqualTo(kIODisplayBrightnessKey) ||
                               paramName->isEqualTo(kIODisplayLinearBrightnessKey));
    if (!isBrightness) {
        return false;
    }

    NVDADisplayFramebuffer *fb = nullptr;
    IODisplay *display = nullptr;
    uint32_t gen = 0U;
    uint16_t maxVal = 100U;
    {
        NVScopedLock guard(_lock);
        if (!_brightnessSupported || _fb == nullptr) {
            return false;
        }
        gen = _generation;
        fb = _fb;
        display = _display;
        maxVal = _maxBrightness;
        fb->retain();
        if (display != nullptr) {
            display->retain();
        }
    }

    const uint16_t clamped = (value > maxVal) ? maxVal : static_cast<uint16_t>(value);
    const bool ok = fb->ddcSetVcpFeature(0x10U, clamped);
    if (ok) {
        bool stillCurrent = false;
        {
            NVScopedLock guard(_lock);
            if (_fb == fb && _display == display && _generation == gen && _brightnessSupported) {
                _currentBrightness = clamped;
                stillCurrent = true;
            }
        }
        if (stillCurrent && display != nullptr) {
            (void)publishDisplayBrightness(display,
                                           _paramsKey,
                                           _brightnessKey,
                                           _linearBrightnessKey,
                                           _commitKey,
                                           _capStringKey,
                                           clamped,
                                           maxVal);
        }
    }
    if (display != nullptr) {
        display->release();
    }
    fb->release();
    return ok;
}

bool NVDisplayParameterHandler::doDataSet(const OSSymbol *paramName, OSData *value) {
    (void)paramName;
    (void)value;
    return false;
}

bool NVDisplayParameterHandler::doUpdate(void) {
    if (_lock == nullptr) {
        return false;
    }
    NVDADisplayFramebuffer *fb = nullptr;
    IODisplay *display = nullptr;
    uint32_t gen = 0U;
    {
        NVScopedLock guard(_lock);
        if (!_brightnessSupported || _fb == nullptr || _display == nullptr) {
            return false;
        }
        gen = _generation;
        fb = _fb;
        display = _display;
        fb->retain();
        display->retain();
    }

    uint16_t curVal = 0U;
    uint16_t maxVal = 0U;
    const bool ok = fb->ddcGetVcpFeature(0x10U, &curVal, &maxVal);
    if (ok && maxVal > 0U) {
        bool stillCurrent = false;
        {
            NVScopedLock guard(_lock);
            if (_fb == fb && _display == display && _generation == gen && _brightnessSupported) {
                _maxBrightness = maxVal;
                _currentBrightness = curVal;
                stillCurrent = true;
            }
        }
        if (stillCurrent) {
            (void)publishDisplayBrightness(display,
                                           _paramsKey,
                                           _brightnessKey,
                                           _linearBrightnessKey,
                                           _commitKey,
                                           _capStringKey,
                                           curVal,
                                           maxVal);
        }
    }
    display->release();
    fb->release();
    return ok;
}
