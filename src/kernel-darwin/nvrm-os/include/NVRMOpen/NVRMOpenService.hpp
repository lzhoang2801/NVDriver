//
// NVRMOpenService.hpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvrmopen_service_hpp
#define nvrmopen_service_hpp

#include <IOKit/IOService.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/IOFilterInterruptEventSource.h>
#include <IOKit/IOTimerEventSource.h>

#include "NVRMOpenInternal.hpp"

class NVDADisplayFramebuffer;
class NVDC;

class NVRMOpen : public IOService {
    OSDeclareDefaultStructors(NVRMOpen);
    typedef IOService super;

private:
    NVRMOpenAdapter *_adapter = nullptr;
    IOPCIDevice *_pciDevice = nullptr;
    NVDADisplayFramebuffer *_framebuffers[NVKMS_KAPI_MAX_HEADS] {};
    NVDC *_agdcService = nullptr;
    uint32_t _fbCount = 0;
    IOLock *_displayStartLock = nullptr;
    IONotifier *_powerSourceMatchNotifier = nullptr;
    IONotifier *_powerSourceInterestNotifier = nullptr;
    IOService *_powerSourceService = nullptr;
    bool _rmGlobalRef = false;
    bool _nvkmsRef = false;
    bool _pmInitialized = false;
    bool _bar1Resized = false;

    void teardown();
    void setupPowerSourceMonitoring();
    void teardownPowerSourceMonitoring();
    void refreshPowerSourceFromService(IOService *service);
    bool probePciBars(uint32_t *outPmcBoot0, uint32_t *outPmcBoot42);
    bool prepareBar1(bool &consoleMoved);
    void clearPciBars();
    bool setupInterrupts();
    void teardownInterrupts();
    bool bringupGspRm();
    void teardownGspRm();
    bool bringupNvkmsAndDisplay();
    void populateConnectorTopology();
    void startDisplayClients(bool initial);
    void stopDisplayClients();
    bool stopAdapter(NVScopedLock &pmGuard);
    void publishGpuRegistryProperties();

    static bool interruptFilter(OSObject *owner, IOFilterInterruptEventSource *sender);
    static void interruptHandler(OSObject *owner, IOInterruptEventSource *sender, int count);
    static void rcTimerHandler(OSObject *owner, IOTimerEventSource *sender);
    static void nvkmsEventCallback(const struct NvKmsKapiEvent *event);
    static bool powerSourcePublished(void *target, void *refCon, IOService *newService, IONotifier *notifier);
    static IOReturn powerSourceInterest(
        void *target, void *refCon, UInt32 messageType, IOService *provider, void *messageArgument, vm_size_t argSize);

public:
    virtual IOService *probe(IOService *provider, SInt32 *score) APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual IOReturn setPowerState(unsigned long powerStateOrdinal, IOService *whatDevice) APPLE_KEXT_OVERRIDE;
    virtual void systemWillShutdown(IOOptionBits specifier) APPLE_KEXT_OVERRIDE;
};

#endif
