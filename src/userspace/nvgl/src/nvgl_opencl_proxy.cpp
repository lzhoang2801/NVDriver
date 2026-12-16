//
// nvgl_opencl_proxy.cpp
// NVGLDriver - Stubs for legacy OpenCL gld* symbols (never links Metal.framework).
// Keeps 100% symbol parity with AppleMetalOpenGLRenderer's 127 gld* exports.
//

#include "nvgl/nvgl_internal.h"

#define NVGL_CL_STUB_RET(name, ret_val)                                                                          \
    extern "C" NVGL_EXPORT intptr_t name(intptr_t a0, intptr_t a1, intptr_t a2, intptr_t a3, intptr_t a4,        \
                                         intptr_t a5, intptr_t a6, intptr_t a7) {                                \
        (void)a0; (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;                          \
        return (ret_val);                                                                                        \
    }

NVGL_CL_STUB_RET(gldBuildComputeProgram, -1)
NVGL_CL_STUB_RET(gldCompileComputeModule, -1)
NVGL_CL_STUB_RET(gldCopyBufferDataToTextureWithQueue, -1)
NVGL_CL_STUB_RET(gldCopyBufferDataWithQueue, -1)
NVGL_CL_STUB_RET(gldCopyTextureDataToBufferWithQueue, -1)
NVGL_CL_STUB_RET(gldCopyTextureDataWithQueue, -1)
NVGL_CL_STUB_RET(gldCreateComputeContext, -1)
NVGL_CL_STUB_RET(gldCreateComputeModule, -1)
NVGL_CL_STUB_RET(gldCreateComputeProgram, -1)
NVGL_CL_STUB_RET(gldCreateDevicePartition, -1)
NVGL_CL_STUB_RET(gldCreateDevicePartitionGroup, -1)
NVGL_CL_STUB_RET(gldCreateKernel, -1)
NVGL_CL_STUB_RET(gldCreateQueue, -1)
NVGL_CL_STUB_RET(gldDestroyComputeContext, 0)
NVGL_CL_STUB_RET(gldDestroyComputeModule, 0)
NVGL_CL_STUB_RET(gldDestroyComputeProgram, 0)
NVGL_CL_STUB_RET(gldDestroyDevicePartition, 0)
NVGL_CL_STUB_RET(gldDestroyDevicePartitionGroup, 0)
NVGL_CL_STUB_RET(gldDestroyKernel, 0)
NVGL_CL_STUB_RET(gldDestroyQueue, 0)
NVGL_CL_STUB_RET(gldExecuteKernel, -1)
NVGL_CL_STUB_RET(gldExecuteNativeKernel, -1)
NVGL_CL_STUB_RET(gldFinishFenceOnQueue, 0)
NVGL_CL_STUB_RET(gldFinishQueue, 0)
NVGL_CL_STUB_RET(gldFlushFenceOnQueue, 0)
NVGL_CL_STUB_RET(gldFlushQueue, 0)
NVGL_CL_STUB_RET(gldGetDevicePartitionInfo, -1)
NVGL_CL_STUB_RET(gldLinkComputeModules, -1)
NVGL_CL_STUB_RET(gldLinkComputeProgram, -1)
NVGL_CL_STUB_RET(gldSetFenceOnQueue, 0)
NVGL_CL_STUB_RET(gldWaitForFenceOnQueue, 0)
NVGL_CL_STUB_RET(gldWriteComputeModuleBinary, -1)
NVGL_CL_STUB_RET(gldWriteComputeProgramBinary, -1)
