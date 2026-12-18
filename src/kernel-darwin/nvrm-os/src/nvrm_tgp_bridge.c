//
// nvrm_tgp_bridge.c
// NVRMOpen
//
// Safe internal RM bridge for opt-in notebook TGP mode (nvrmtgp=1).
// Compiled with OGKM internal headers so upstream open-gpu-kernel-modules remains unmodified.
//

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wimplicit-int-conversion"
#pragma clang diagnostic ignored "-Wshorten-64-to-32"
#include <nv.h>
#include <nv-priv.h>
#include <os/os.h>
#include <osapi.h>
#include "gpu/gpu.h"
#include <core/thread_state.h>
#include <core/locks.h>
#include "rmapi/rmapi.h"
#include "ctrl/ctrl2080/ctrl2080internal.h"
#pragma clang diagnostic pop

NV_STATUS nvrm_pmgr_configure_tgp(nv_state_t *nv, NvU8 enable);

NV_STATUS nvrm_pmgr_configure_tgp(nv_state_t *nv, NvU8 enable)
{
    THREAD_STATE_NODE threadState;
    NV_STATUS st;
    void *fp;
    nvidia_stack_t *sp = NULL;
    NV2080_CTRL_CMD_INTERNAL_PMGR_PFM_REQ_HNDLR_CONFIGURE_TGP_MODE_PARAMS params;

    if (nv == NULL) {
        return NV_ERR_INVALID_ARGUMENT;
    }

    params.bEnable = enable ? NV_TRUE : NV_FALSE;
    NV_ENTER_RM_RUNTIME(sp, fp);
    threadStateInit(&threadState, THREAD_STATE_FLAGS_NONE);
    if ((st = rmapiLockAcquire(API_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI)) == NV_OK) {
        OBJGPU *pGpu = NV_GET_NV_PRIV_PGPU(nv);
        if (pGpu == NULL) {
            st = NV_ERR_INVALID_STATE;
        } else if ((st = rmDeviceGpuLocksAcquire(pGpu, GPUS_LOCK_FLAGS_NONE, RM_LOCK_MODULES_OSAPI)) == NV_OK) {
            if (!pGpu->getProperty(pGpu, PDB_PROP_GPU_IS_MOBILE)) {
                st = NV_ERR_NOT_SUPPORTED;
            } else if (!FULL_GPU_SANITY_CHECK(pGpu)) {
                st = NV_ERR_GPU_NOT_FULL_POWER;
            } else {
                RM_API *pRmApi = GPU_GET_PHYSICAL_RMAPI(pGpu);
                st = pRmApi->Control(pRmApi,
                                     pGpu->hInternalClient,
                                     pGpu->hInternalSubdevice,
                                     NV2080_CTRL_CMD_INTERNAL_PMGR_PFM_REQ_HNDLR_CONFIGURE_TGP_MODE,
                                     &params,
                                     sizeof(params));
            }
            rmDeviceGpuLocksRelease(pGpu, GPUS_LOCK_FLAGS_NONE, NULL);
        }
        rmapiLockRelease();
    }
    threadStateFree(&threadState, THREAD_STATE_FLAGS_NONE);
    NV_EXIT_RM_RUNTIME(sp, fp);
    return st;
}
