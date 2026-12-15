#pragma once

#include "nvkms-dpy.h"
#include "nvkms-hdmi.h"

static inline NvBool nvDarwinHdmiRgbAllowed(const NVDpyEvoRec *dpy,
                                            const struct NvKmsModeValidationParams *params,
                                            const NVT_TIMING *timing) {
    if (nvHdmi204k60HzRGB444Allowed(dpy, params, timing)) {
        return NV_TRUE;
    }

    if (!timing->etc.rgb444.bpc.bpc8 || !timing->pclk1khz) {
        return NV_FALSE;
    }

    const NvU32 tmdsKHz = dpy->parsedEdid.info.hdmiLlcInfo.effective_tmds_clock * 5000U;
    const NvU32 sinkKHz = tmdsKHz ? NV_MIN(tmdsKHz, 340000U) : 165000U;
    const NvU32 limitKHz = NV_MIN(sinkKHz, dpy->maxSingleLinkPixelClockKHz);
    const NvU32 bpc = nvDpyGetOutputColorFormatInfo(dpy).rgb444.maxBpc;
    return bpc >= 8U && (NvU64)timing->pclk1khz * bpc <= (NvU64)limitKHz * 8U;
}

#define nvHdmi204k60HzRGB444Allowed nvDarwinHdmiRgbAllowed
