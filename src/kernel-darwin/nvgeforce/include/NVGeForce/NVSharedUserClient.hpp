//
// NVSharedUserClient.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvshared_user_client_hpp
#define nvgeforce_nvshared_user_client_hpp

#include <stdint.h>
#include <IOKit/IOLocks.h>

#include "ioaccel_abi/ioaccel_family2.hpp"
#include "NVRMOpen/NVRMOpenKPI.h"
#include "NVGeForce/NVKernelDarwinABI.h"
#include "NVGeForce/NVDisplayAndMemory.hpp"

class NVAccelerator;
class NVShared;

class NVSharedUserClient : public IOAccelSharedUserClient2 {
    OSDeclareDefaultStructors(NVSharedUserClient);
    typedef IOAccelSharedUserClient2 super;

private:
    using VaNode = NVTask::NvkVaNode;
    static constexpr uint32_t kVaBuckets = 512U;
    static constexpr uint32_t kMaxVaCount = 65536U;

    NVAccelerator *_accel = nullptr;
    NVShared *_nvShared = nullptr;
    NVTask *_nvTask = nullptr;
    IOLock *_vmLock = nullptr;
    uint32_t _active = 0;

    VaNode *_vaBuckets[kVaBuckets] {};
    uint32_t _vaCount = 0;
    uint32_t _nextVaHandleId = 1U;

    bool ensureClientBoundLocked();

    VaNode *findVaNodeLocked(uint32_t handleId);
    VaNode *removeVaNodeLocked(uint32_t handleId);

    IOReturn handleGetDeviceInfo(IOExternalMethodArguments *args);
    IOReturn handleVaReserve(IOExternalMethodArguments *args);
    IOReturn handleVaFree(IOExternalMethodArguments *args);
    IOReturn handleVaBind(IOExternalMethodArguments *args);
    IOReturn handleVaUnbind(IOExternalMethodArguments *args);
    IOReturn handleReadPtimer(IOExternalMethodArguments *args);

public:
    static NVSharedUserClient *withAccelerator(NVAccelerator *accel);

    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void sharedStop() APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientClose(void) APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual IOReturn externalMethod(uint32_t selector,
                                    IOExternalMethodArguments *arguments,
                                    IOExternalMethodDispatch *dispatch = nullptr,
                                    OSObject *target = nullptr,
                                    void *reference = nullptr) APPLE_KEXT_OVERRIDE;
};

#endif
