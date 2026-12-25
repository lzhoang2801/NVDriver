//
// ioaccel_family2.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_ioaccel_family2_hpp
#define nvgeforce_ioaccel_family2_hpp

#include "ioaccel_types.hpp"

class IOGraphicsAccelerator2 : public IOAccelerator {
    OSDeclareAbstractStructors(IOGraphicsAccelerator2);

public:
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual IOReturn setProperties(OSObject *properties) APPLE_KEXT_OVERRIDE;
    virtual bool requestTerminate(IOService *provider, IOOptionBits options) APPLE_KEXT_OVERRIDE;
    virtual bool didTerminate(IOService *provider, IOOptionBits options, bool *defer) APPLE_KEXT_OVERRIDE;
    virtual IOReturn configureReport(IOReportChannelList *channels,
                                     IOReportConfigureAction action,
                                     void *result,
                                     void *destination) APPLE_KEXT_OVERRIDE;
    virtual IOReturn updateReport(IOReportChannelList *channels,
                                  IOReportUpdateAction action,
                                  void *result,
                                  void *destination) APPLE_KEXT_OVERRIDE;
    virtual bool terminate(IOOptionBits options = 0) APPLE_KEXT_OVERRIDE;
    virtual bool finalize(IOOptionBits options) APPLE_KEXT_OVERRIDE;
    virtual IOReturn requestProbe(IOOptionBits options) APPLE_KEXT_OVERRIDE;
    virtual IOReturn message(UInt32 type, IOService *provider, void *argument = NULL) APPLE_KEXT_OVERRIDE;
    virtual IOReturn newUserClient(task *owningTask, void *securityID, uint32_t type, IOUserClient **handler)
        APPLE_KEXT_OVERRIDE;
    virtual IOWorkLoop *getWorkLoop() const APPLE_KEXT_OVERRIDE {
        return *reinterpret_cast<IOWorkLoop *const *>(reinterpret_cast<const uint8_t *>(this) + 0xf0);
    }

    virtual void acceleratorDidLock(char const *, int);
    virtual void acceleratorWillUnlock(char const *, int);
    virtual uint32_t tmpTotalVRAM() {
        return *reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(this) + 0xca8);
    }
    virtual uint64_t totalTextureMemory() {
        return *reinterpret_cast<const uint64_t *>(reinterpret_cast<const uint8_t *>(this) + 0xca8);
    }
    virtual bool isIdle();
    virtual IOMemoryDescriptor *getStampMemory(unsigned int *) = 0;
    virtual IOAccelEventMachine2 *createEventMachine();
    virtual IOAccelEventMachine2 *newEventMachine() = 0;
    virtual void newClientSharedRO();
    virtual void newClientSharedRW();
    virtual void deleteClientSharedRO(IOAccelClientSharedRO *);
    virtual void deleteClientSharedRW(IOAccelClientSharedRW *);
    virtual IOAccelShared2 *createShared(task *);
    virtual IOAccelSysMemory *createSysMemory();
    virtual IOAccelVidMemory *createVidMemory(IOAccelShared2 *, IOAccelResource2 *, unsigned long long, void *);
    virtual IOAccelMemoryMap *createMemoryMap(IOAccelTask *, IOAccelMemory *, unsigned int);
    virtual IOAccelResource2 *createResource(IOAccelShared2 *, unsigned int);
    virtual IOAccelCommandDescriptor *createCommandDescriptor();
    virtual void deleteCommandDescriptor(IOAccelCommandDescriptor *);
    virtual IOAccelBlockFence *newBlockFence();
    virtual void scrubEvents();
    virtual IOAccelDrawable2 *createDrawable(IOAccelSurface *, IOAccelShared2 *, bool);
    virtual unsigned int resourceTypeForIOSurface(IOSurface *);
    virtual IOAccelDisplayPipe *createDisplayPipe(IOFramebuffer *, unsigned int);
    virtual IOMemoryDescriptor *createMemoryDescriptorWithAddressRange(unsigned long long,
                                                                       unsigned long long,
                                                                       unsigned int,
                                                                       task *);
    virtual IOMemoryDescriptor *createMemoryDescriptorWithPersistentMemoryDescriptor(IOMemoryDescriptor *);
    virtual IOBufferMemoryDescriptor *createBufferMemoryDescriptorWithOptions(unsigned int,
                                                                              unsigned long,
                                                                              unsigned long);
    virtual IOBufferMemoryDescriptor *createBufferMemoryDescriptorInTaskWithOptions(task *,
                                                                                    unsigned int,
                                                                                    unsigned long,
                                                                                    unsigned long);
    virtual void freeAllGPUMappings();
    virtual void freeWaitToPrepareVidMemory(IOAccelVidMemory *, bool, bool);
    virtual void freeWaitToPrepareVidMap(IOAccelMemoryMap *, bool, bool);
    virtual void unwireAllVidMemory();
    virtual void freeAllVidMemoryMappings();
    virtual void pageoffSurfaceInLinear();
    virtual void freeWaitToPrepareSysMemory(IOAccelSysMemory *, bool);
    virtual void freeWaitToPrepareSysMap(IOAccelMemoryMap *, bool);
    virtual void collectGartWirings();
    virtual void unwireAllSysMemory();
    virtual void freeAllSysMemoryMappings();
    virtual uint64_t getMaxSingleSysMemorySize();
    virtual uint64_t getMaxWiredSysMemorySize();
    virtual IOAccelTask *createUserGPUTask() = 0;
    virtual void acceleratorFinalize();
    virtual bool submitSwapCopy(IOAccelEvent *, IOAccelResource2 *, IOAccelResource2 *);
    virtual void populateAccelConfig(IOAccelConfig *) = 0;
    virtual uint64_t calcMaxGPUPhysicalMemoryBytes(unsigned long long);
    virtual bool configureDevice(IOPCIDevice *) = 0;
    virtual void teardownDevice(IOPCIDevice *) = 0;
    virtual IOAccelTask *createKernelGPUTask() = 0;
    virtual void systemWillSleep();
    virtual void systemDidWake();
    virtual void systemWillChangeSpeed();
    virtual void systemDidChangeSpeed();
    virtual bool configIsHeadless();
    virtual IOAccelDisplayMachine *newDisplayMachine() = 0;
    virtual IOAccelShared2 *newShared();
    virtual IOAccelSharedUserClient2 *newSharedUserClient();
    virtual IOAccelDevice2 *newDevice();
    virtual IOAccelGLContext2 *newGLContext() = 0;
    virtual IOAccelCLContext2 *newCLContext() = 0;
    virtual IOAccelSurface *newSurface() = 0;
    virtual IOAccel2DContext2 *new2DContext() = 0;
    virtual IOAccelVideoContext2 *newVideoContext() = 0;
    virtual IOAccelDisplayPipe *newDisplayPipe();
    virtual IOAccelDrawable2 *newDrawable();
    virtual IOAccelContext2 *newContext(unsigned int);
    virtual IOAccelSysMemory *newSysMemory() = 0;
    virtual IOAccelVidMemory *newVidMemory() = 0;
    virtual IOAccelResource2 *newResource() = 0;
    virtual void newCommandDescriptor();
    virtual IOAccelStatistics2 *newStatistics();
    virtual IOAccelMemoryMap *newMemoryMap() = 0;
    virtual void getMaxResourceSize();
    virtual IOAccelRemoteMemory *newRemoteMemory();
    virtual void createRemoteMemory(IOAccelShared2 *, unsigned long long, unsigned int, unsigned int);
    virtual void newContextEventFence();
    virtual IODMACommand *createIODMACommand();
    virtual void triage(char **, unsigned long long *);
    virtual void _RESERVEDIOGraphicsAccelerator3();
    virtual void _RESERVEDIOGraphicsAccelerator4();
    virtual void _RESERVEDIOGraphicsAccelerator5();
    virtual void describeDriverAllocations(IOAccelAllocationInfo *);
    virtual IOAccelCommandQueue *newCommandQueue();
    virtual void ktraceStateChanged();

    void signalStampsUpdated();
    void enableAccelerator();
    void disableAccelerator();
    bool freeToPrepareMemory(IOAccelMemory *);
    bool freeToPrepareMapping(IOAccelMemoryMap *);
    void purgeAllVidMemory();

protected:
    uint8_t _ioaccel_opaque_IOGraphicsAccelerator2[3408];
};
static_assert(sizeof(IOGraphicsAccelerator2) == 3544, "ABI sizeof mismatch for IOGraphicsAccelerator2");

class IOAccelSubmitter2 : public IOUserClient {
    OSDeclareAbstractStructors(IOAccelSubmitter2);

public:
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual task *getOwningTask() const = 0;
    virtual IOAccelTask *getGPUTask() const = 0;
    virtual int getOwningTaskPid() const = 0;
    virtual void affectedByHardwareReset(bool, unsigned int) = 0;
    virtual void retireCommandBuffer(IOAccelEventFence *) {}
    virtual bool shouldHardwareCommandNooped() = 0;
    virtual void orphanClientMappings(OSSet *);
    virtual void setProtectionOptions(unsigned long long);
    virtual void setSubmissionError(unsigned int) {}
    virtual void _RESERVEDIOAccelSubmitter0();
    virtual void _RESERVEDIOAccelSubmitter1();
    virtual void _RESERVEDIOAccelSubmitter2();
    virtual void _RESERVEDIOAccelSubmitter3();
    virtual void _RESERVEDIOAccelSubmitter4();
    virtual void _RESERVEDIOAccelSubmitter5();
    virtual bool isOpportunisticWorkload() const { return false; }

protected:
    uint8_t _ioaccel_opaque_IOAccelSubmitter2[1168];
};
static_assert(sizeof(IOAccelSubmitter2) == 1384, "ABI sizeof mismatch for IOAccelSubmitter2");

class IOAccelCommandQueue : public IOAccelSubmitter2 {
    OSDeclareDefaultStructors(IOAccelCommandQueue);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual bool finalize(IOOptionBits options) APPLE_KEXT_OVERRIDE;
    virtual bool attach(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual IOReturn externalMethod(uint32_t selector,
                                    IOExternalMethodArguments *arguments,
                                    IOExternalMethodDispatch *dispatch = NULL,
                                    OSObject *target = NULL,
                                    void *reference = NULL) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientClose(void) APPLE_KEXT_OVERRIDE;
    virtual IOReturn connectClient(IOUserClient *client) APPLE_KEXT_OVERRIDE;
    virtual task *getOwningTask() const APPLE_KEXT_OVERRIDE {
        return *reinterpret_cast<task *const *>(reinterpret_cast<const uint8_t *>(this) + 0x570);
    }
    virtual IOAccelTask *getGPUTask() const APPLE_KEXT_OVERRIDE {
        return *reinterpret_cast<IOAccelTask *const *>(reinterpret_cast<const uint8_t *>(this) + 0x5b0);
    }
    virtual int getOwningTaskPid() const APPLE_KEXT_OVERRIDE {
        return *reinterpret_cast<const int *>(reinterpret_cast<const uint8_t *>(this) + 0x578);
    }
    virtual void affectedByHardwareReset(bool, unsigned int) APPLE_KEXT_OVERRIDE {}
    virtual void retireCommandBuffer(IOAccelEventFence *) APPLE_KEXT_OVERRIDE;
    virtual bool shouldHardwareCommandNooped() APPLE_KEXT_OVERRIDE { return false; }
    virtual void setSubmissionError(unsigned int) APPLE_KEXT_OVERRIDE;
    virtual bool isOpportunisticWorkload() const APPLE_KEXT_OVERRIDE;

    virtual bool commandQueueStart();
    virtual void commandQueueStop();
    virtual IOAccelSegmentResourceList *parseSegmentList(IOAccelShared2 *, IOAccelSegmentResourceListHeader const *);
    virtual void processSegment(IOAccelSegmentResourceList *,
                                IOAccelKernelCommand const *,
                                IOAccelKernelCommand const *);
    virtual void processSegmentKernelCommands(IOAccelSegmentResourceList *,
                                              IOAccelKernelCommand const *,
                                              IOAccelKernelCommand const *);
    virtual void processSegmentKernelCommand(IOAccelSegmentResourceList *,
                                             IOAccelKernelCommand const *,
                                             IOAccelKernelCommand const *);
    virtual void beginCoalescedSegment();
    virtual void endCoalescedSegment();
    virtual void processCommandBuffer(unsigned int, unsigned int);
    virtual IOReturn setPriority(eIOAccelCommandQueuePriority);
    virtual IOAccelSegmentResourceList *parseSegmentList(IOAccelShared2 *,
                                                         IOAccelSegmentResourceListHeader const *,
                                                         IOAccelDeviceShmem *);
    virtual void processKernelCommands(IOAccelKernelCommand const *, IOAccelKernelCommand const *);
    virtual void processKernelCommand(IOAccelKernelCommand const *, IOAccelKernelCommand const *);
    virtual void _RESERVEDIOAccelCommandQueue0();
    virtual void _RESERVEDIOAccelCommandQueue1();
    virtual void _RESERVEDIOAccelCommandQueue2();
    virtual void _RESERVEDIOAccelCommandQueue3();
    virtual void _RESERVEDIOAccelCommandQueue4();
    virtual void _RESERVEDIOAccelCommandQueue5();
    virtual bool canSubmitCommandBuffer() { return true; }
    virtual void pauseSubmitCommandBuffer() { IOSleep(1); }

protected:
    uint8_t _ioaccel_opaque_IOAccelCommandQueue[320];
};
static_assert(sizeof(IOAccelCommandQueue) == 1704, "ABI sizeof mismatch for IOAccelCommandQueue");

class IOAccelChannel2 : public OSObject {
    OSDeclareAbstractStructors(IOAccelChannel2);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;

    virtual bool init(IOGraphicsAccelerator2 *, int);
    virtual IOAccelEvent *getFirstPendingEvent() = 0;
    virtual void setStampIndex(int);
    virtual IOReturn submitCommands(IOAccelCommandDescriptor *) = 0;
    virtual void mergeEventExcluding(IOAccelEvent *src, IOAccelEvent *dst);
    virtual void setEventStamp(IOAccelEvent *);
    virtual void incrementStamp();
    virtual void writeStampCommand(IOAccelEventQueue *, vendevtCommandRec *);
    virtual void writeEventBarrierCommand(IOAccelEventQueue *, IOAccelEvent *, vendevtBarrierRec *);
    virtual void restart() = 0;
    virtual void submitterDestroyed(IOAccelSubmitter2 *) {}
    virtual void getChannelLabel() const;
    virtual void triage(char **, unsigned long long *);
    virtual void _RESERVEDIOAccelChannel2();
    virtual void _RESERVEDIOAccelChannel3();
    virtual void _RESERVEDIOAccelChannel4();
    virtual void _RESERVEDIOAccelChannel5();

protected:
    uint8_t _ioaccel_opaque_IOAccelChannel2[96];
};
static_assert(sizeof(IOAccelChannel2) == 112, "ABI sizeof mismatch for IOAccelChannel2");

class IOAccelFIFOChannel2 : public IOAccelChannel2 {
    OSDeclareDefaultStructors(IOAccelFIFOChannel2);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual IOAccelEvent *getFirstPendingEvent() APPLE_KEXT_OVERRIDE;
    virtual IOReturn submitCommands(IOAccelCommandDescriptor *) APPLE_KEXT_OVERRIDE;
    virtual void writeStampCommand(IOAccelEventQueue *, vendevtCommandRec *) APPLE_KEXT_OVERRIDE;
    virtual void restart() APPLE_KEXT_OVERRIDE;
    virtual void submitterDestroyed(IOAccelSubmitter2 *) APPLE_KEXT_OVERRIDE;
    virtual void triage(char **, unsigned long long *) APPLE_KEXT_OVERRIDE;

    virtual bool init(IOGraphicsAccelerator2 *, int, int, int, int);
    virtual void finishChannel();
    virtual void logRingBuffer();
    virtual void pruneRingBuffer();
    virtual void waitForRingBufferSpace();
    virtual void _RESERVEDIOAccelFIFOChannel0();
    virtual void _RESERVEDIOAccelFIFOChannel1();
    virtual void _RESERVEDIOAccelFIFOChannel2();
    virtual void _RESERVEDIOAccelFIFOChannel3();
    virtual void _RESERVEDIOAccelFIFOChannel4();
    virtual void _RESERVEDIOAccelFIFOChannel5();

protected:
    uint8_t _ioaccel_opaque_IOAccelFIFOChannel2[120];
};
static_assert(sizeof(IOAccelFIFOChannel2) == 232, "ABI sizeof mismatch for IOAccelFIFOChannel2");

class IOAccelEventMachine2 : public OSObject {
    OSDeclareAbstractStructors(IOAccelEventMachine2);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool init(IOGraphicsAccelerator2 *, unsigned int, int);
    virtual void *getClientTestEventFunc() = 0;
    virtual void getNumStamps();
    virtual void setStampBaseAddress(unsigned int volatile *);
    virtual uint32_t getStampOffset(int);
    virtual bool initEvent(IOAccelEvent *) = 0;
    virtual void cleanEvent(IOAccelEvent *) = 0;
    virtual void finishStamp(int) = 0;
    virtual void finishAllStamps() = 0;
    virtual bool testStamp(int) = 0;
    virtual bool testAllStamps() = 0;
    virtual bool testAllStampsUnlocked() = 0;
    virtual void finishEventUnlocked(IOAccelEvent *) = 0;
    virtual bool testEventUnlocked(IOAccelEvent *) = 0;
    virtual void finishEvent(IOAccelEvent *) = 0;
    virtual bool testEvent(IOAccelEvent *) = 0;
    virtual void finishEventExcluding(IOAccelEvent *, int) = 0;
    virtual bool testEventExcluding(IOAccelEvent *, int) = 0;
    virtual void moveEvent(IOAccelEvent *, IOAccelEvent *) = 0;
    virtual void copyEvent(IOAccelEvent *, IOAccelEvent *) = 0;
    virtual void mergeEvent(IOAccelEvent *, IOAccelEvent *) = 0;
    virtual void copyEventExcluding(IOAccelEvent *, IOAccelEvent *, int) = 0;
    virtual void mergeEventExcluding(IOAccelEvent *, IOAccelEvent *, int) = 0;
    virtual void setEventStamp(int, IOAccelEvent *) = 0;
    virtual void incrementStamp(int) = 0;
    virtual void writeStampCommand(int, IOAccelEventQueue *, vendevtCommandRec *) = 0;
    virtual void writeEventStampCommand(int, IOAccelEventQueue *, IOAccelEvent *, vendevtCommandRec *) = 0;
    virtual void writeEventBarrierCommand(IOAccelEventQueue *, IOAccelEvent *, vendevtBarrierRec *, int) = 0;
    virtual void logCommandSubmission(int) = 0;
    virtual bool stampIsIncremented() = 0;
    virtual uint32_t getStamp(int) = 0;
    virtual bool checkGPUProgress() = 0;
    virtual bool checkChannelProgress(int) = 0;
    virtual IOAccelChannel2 *eventTimeout(int) = 0;
    virtual void signalStamp(int, unsigned int);
    virtual void collectAllLiveEventIfNeeded() {}
    virtual IOReturn waitForStamp(int, unsigned int, unsigned int *);
    virtual void enableStampInterrupt(int);
    virtual void disableStampInterrupt(int);
    virtual void deviceTerminatedUnlocked();
    virtual void enableEventStampInterrupts(IOAccelEvent const *) = 0;
    virtual void disableEventStampInterrupts(IOAccelEvent const *) = 0;
    virtual void stop();
    virtual void scrubEvent(IOAccelEvent *) = 0;
    virtual void triage(char **, unsigned long long *) = 0;
    virtual void _RESERVEDIOAccelEventMachine2();
    virtual void _RESERVEDIOAccelEventMachine3();
    virtual void _RESERVEDIOAccelEventMachine4();
    virtual void _RESERVEDIOAccelEventMachine5();

    void signalAllStamps();

protected:
    uint8_t _ioaccel_opaque_IOAccelEventMachine2[224];
};
static_assert(sizeof(IOAccelEventMachine2) == 240, "ABI sizeof mismatch for IOAccelEventMachine2");

class IOAccelEventMachineFast2 : public IOAccelEventMachine2 {
    OSDeclareAbstractStructors(IOAccelEventMachineFast2);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool init(IOGraphicsAccelerator2 *, unsigned int, int) APPLE_KEXT_OVERRIDE;
    virtual void *getClientTestEventFunc() APPLE_KEXT_OVERRIDE;
    virtual bool initEvent(IOAccelEvent *) APPLE_KEXT_OVERRIDE;
    virtual void cleanEvent(IOAccelEvent *) APPLE_KEXT_OVERRIDE;
    virtual void finishStamp(int) APPLE_KEXT_OVERRIDE;
    virtual void finishAllStamps() APPLE_KEXT_OVERRIDE;
    virtual bool testStamp(int) APPLE_KEXT_OVERRIDE;
    virtual bool testAllStamps() APPLE_KEXT_OVERRIDE;
    virtual bool testAllStampsUnlocked() APPLE_KEXT_OVERRIDE;
    virtual void finishEventUnlocked(IOAccelEvent *) APPLE_KEXT_OVERRIDE;
    virtual bool testEventUnlocked(IOAccelEvent *) APPLE_KEXT_OVERRIDE;
    virtual void finishEvent(IOAccelEvent *) APPLE_KEXT_OVERRIDE;
    virtual bool testEvent(IOAccelEvent *) APPLE_KEXT_OVERRIDE;
    virtual void finishEventExcluding(IOAccelEvent *, int) APPLE_KEXT_OVERRIDE;
    virtual bool testEventExcluding(IOAccelEvent *, int) APPLE_KEXT_OVERRIDE;
    virtual void moveEvent(IOAccelEvent *, IOAccelEvent *) APPLE_KEXT_OVERRIDE;
    virtual void copyEvent(IOAccelEvent *, IOAccelEvent *) APPLE_KEXT_OVERRIDE;
    virtual void mergeEvent(IOAccelEvent *, IOAccelEvent *) APPLE_KEXT_OVERRIDE;
    virtual void copyEventExcluding(IOAccelEvent *, IOAccelEvent *, int) APPLE_KEXT_OVERRIDE;
    virtual void mergeEventExcluding(IOAccelEvent *, IOAccelEvent *, int) APPLE_KEXT_OVERRIDE;
    virtual void setEventStamp(int, IOAccelEvent *) APPLE_KEXT_OVERRIDE;
    virtual void incrementStamp(int) APPLE_KEXT_OVERRIDE;
    virtual void writeStampCommand(int, IOAccelEventQueue *, vendevtCommandRec *) APPLE_KEXT_OVERRIDE;
    virtual void writeEventStampCommand(int, IOAccelEventQueue *, IOAccelEvent *, vendevtCommandRec *)
        APPLE_KEXT_OVERRIDE;
    virtual void writeEventBarrierCommand(IOAccelEventQueue *, IOAccelEvent *, vendevtBarrierRec *, int)
        APPLE_KEXT_OVERRIDE;
    virtual void logCommandSubmission(int) APPLE_KEXT_OVERRIDE;
    virtual bool stampIsIncremented() APPLE_KEXT_OVERRIDE;
    virtual uint32_t getStamp(int) APPLE_KEXT_OVERRIDE;
    virtual bool checkGPUProgress() APPLE_KEXT_OVERRIDE;
    virtual bool checkChannelProgress(int) APPLE_KEXT_OVERRIDE;
    virtual IOAccelChannel2 *eventTimeout(int) APPLE_KEXT_OVERRIDE;
    virtual void deviceTerminatedUnlocked() APPLE_KEXT_OVERRIDE;
    virtual void enableEventStampInterrupts(IOAccelEvent const *) APPLE_KEXT_OVERRIDE;
    virtual void disableEventStampInterrupts(IOAccelEvent const *) APPLE_KEXT_OVERRIDE;
    virtual void scrubEvent(IOAccelEvent *) APPLE_KEXT_OVERRIDE;
    virtual void triage(char **, unsigned long long *) APPLE_KEXT_OVERRIDE;

    virtual void writeStamp(int, vendevtCommandRec *, unsigned int) = 0;
    virtual void prepareBarrier(vendevtBarrierRec *) = 0;
    virtual bool completeBarrier(vendevtBarrierRec *) = 0;
    virtual void writeBarrierElement(vendevtBarrierRec *, int, unsigned int) = 0;
    virtual void waitForAnyStamp(IOAccelEvent *, int *);
    virtual void _RESERVEDIOAccelEventMachineFast0();
    virtual void _RESERVEDIOAccelEventMachineFast1();
    virtual void _RESERVEDIOAccelEventMachineFast2();
    virtual void _RESERVEDIOAccelEventMachineFast3();
    virtual void _RESERVEDIOAccelEventMachineFast4();
    virtual void _RESERVEDIOAccelEventMachineFast5();

protected:
    uint8_t _ioaccel_opaque_IOAccelEventMachineFast2[3136];
};
static_assert(sizeof(IOAccelEventMachineFast2) == 3376, "ABI sizeof mismatch for IOAccelEventMachineFast2");

class IOAccelEventFence : public OSObject {
    OSDeclareAbstractStructors(IOAccelEventFence);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool init(IOGraphicsAccelerator2 *, IOAccelSubmitter2 *);
    virtual void notifyClient() = 0;

protected:
    uint8_t _ioaccel_opaque_IOAccelEventFence[184];
};
static_assert(sizeof(IOAccelEventFence) == 200, "ABI sizeof mismatch for IOAccelEventFence");

class IOAccelBlockFence : public IOAccelEventFence {
    OSDeclareDefaultStructors(IOAccelBlockFence);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual void notifyClient() APPLE_KEXT_OVERRIDE;
    virtual bool init(IOGraphicsAccelerator2 *,
                      IOAccelSubmitter2 *,
                      IOAccelBlockFencePort2 *,
                      unsigned long long,
                      unsigned long long);
    virtual void getHostTime(unsigned long long *, unsigned long long *);

protected:
    uint8_t _ioaccel_opaque_IOAccelBlockFence[24];
};
static_assert(sizeof(IOAccelBlockFence) == 224, "ABI sizeof mismatch for IOAccelBlockFence");

// Size varies across OS releases, so callers only use kernel-owned pointers.
class IOAccelFenceMachine final : public OSObject {
public:
    IOAccelFenceMachine() = delete;
    IOAccelFenceMachine(const IOAccelFenceMachine &) = delete;
    IOAccelFenceMachine &operator=(const IOAccelFenceMachine &) = delete;
    static void *operator new(size_t) = delete;

    void guiltyForHardwareReset(IOAccelCommandQueue *, unsigned int);
    void setErrorOnEventFenceWithID(IOAccelSubmitter2 *, unsigned long long, unsigned int);
};

class IOAccelDisplayMachine : public IOService {
    OSDeclareAbstractStructors(IOAccelDisplayMachine);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;

    virtual bool init(IOGraphicsAccelerator2 *);
    virtual bool start(IOPCIDevice *);
    virtual void stop();
    virtual bool displayModeWillChange() = 0;
    virtual bool displayModeDidChange() = 0;
    virtual IOAccelMemory *initFramebufferResource(unsigned int, unsigned int, IOFramebuffer *, IOAccelResource2 *);
    virtual void destroyFramebufferResource(unsigned int, unsigned int, IOFramebuffer *, IOAccelResource2 *);
    virtual void triage(char **, unsigned long long *);
    virtual void _RESERVEDIOAccelDisplayMachine1();
    virtual void _RESERVEDIOAccelDisplayMachine2();
    virtual void _RESERVEDIOAccelDisplayMachine3();
    virtual void _RESERVEDIOAccelDisplayMachine4();
    virtual void _RESERVEDIOAccelDisplayMachine5();
    virtual bool framebuffer_will_power_off(unsigned int);
    virtual bool framebuffer_did_power_on(unsigned int);
    virtual bool display_mode_will_change(unsigned int);
    virtual bool display_mode_did_change(unsigned int);
    virtual bool found_framebuffer(IOFramebuffer *);

protected:
    uint8_t _ioaccel_opaque_IOAccelDisplayMachine[240];
};
static_assert(sizeof(IOAccelDisplayMachine) == 376, "ABI sizeof mismatch for IOAccelDisplayMachine");

class IOAccelDisplayPipe : public IOService {
    OSDeclareDefaultStructors(IOAccelDisplayPipe);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;

    virtual bool init(IOGraphicsAccelerator2 *, IOAccelDisplayMachine *, IOFramebuffer *, unsigned int);
    virtual IOAccelMemory *initFramebufferResource(unsigned int, IOAccelResource2 *);
    virtual void destroyFramebufferResource(unsigned int, IOAccelResource2 *);
    virtual void displayModeWillChange();
    virtual void displayModeDidChange();
    virtual void enableVBLInterrupt();
    virtual void disableVBLInterrupt();
    virtual void enableTransactionInterrupt();
    virtual void disableTransactionInterrupt();
    virtual IOAccelDisplayPipeTransaction2 *newDisplayPipeTransaction();
    virtual IOReturn validateTransaction(IOAccelDisplayPipeTransaction2 *);
    virtual IOReturn performTransaction(IOAccelDisplayPipeTransaction2 *);
    virtual bool isTransactionComplete(IOAccelDisplayPipeTransaction2 *);
    virtual IOReturn submitTransaction(IOAccelDisplayPipeTransaction2 *);
    virtual IOReturn getDisplayModePipeScalerSetup(IOAccelDisplayPipeScaler *);
    virtual IOWorkLoop *createWorkLoop();
    virtual OSObject *copyCapabilities();
    virtual void beginTransaction(IOAccelEvent *);
    virtual void signalTransactionComplete(IOAccelEvent *);
    virtual void framebufferTerminated();
    virtual bool wsaaEnterDefer(int);
    virtual bool wsaaWillExitDefer(int);
    virtual bool wsaaDidExitDefer(int);
    virtual bool wsaaWillEnterDefer(int);
    virtual bool wsaaDidEnterDefer(int);
    virtual void willPowerOff();
    virtual void didPowerOn();
    virtual void logTransactionTimeoutDiagnosisReport();
    virtual int32_t getStampIndex() const;
    virtual void triage(char **, unsigned long long *);
    virtual void _RESERVEDIOAccelDisplayPipe1();
    virtual void _RESERVEDIOAccelDisplayPipe2();
    virtual void _RESERVEDIOAccelDisplayPipe3();
    virtual void _RESERVEDIOAccelDisplayPipe4();
    virtual void _RESERVEDIOAccelDisplayPipe5();
    virtual void _RESERVEDIOAccelDisplayPipe6();
    virtual void _RESERVEDIOAccelDisplayPipe7();
    virtual bool framebuffer_will_power_off();
    virtual bool framebuffer_did_power_on();
    virtual void framebuffer_terminated();

    IOFramebuffer *getFramebuffer() const;
    unsigned int getFramebufferIndex() const;
    void completeTransaction(IOAccelDisplayPipeTransaction2 *txn);
    void signalTransactionInterrupt(void *param);
    void signalVBLInterrupt(void *param);
    void reportVRRStampInfo(IOAccelDisplayPipeVRRTimeStampInfo *info);

protected:
    uint8_t _ioaccel_opaque_IOAccelDisplayPipe[656];
};
static_assert(sizeof(IOAccelDisplayPipe) == 792, "ABI sizeof mismatch for IOAccelDisplayPipe");

class IOAccelDisplayPipeGammaTable2 : public OSObject {
    OSDeclareDefaultStructors(IOAccelDisplayPipeGammaTable2);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;

    uint32_t getTableCount() const;

    // Read IEEE-754 float bits directly without SSE/XMM instructions in kernel context.
    bool readEntryBits(uint32_t index, uint32_t *outR, uint32_t *outG, uint32_t *outB) const {
        const auto *data = *reinterpret_cast<const uint8_t *const *>(reinterpret_cast<const uint8_t *>(this) + 0x10);
        if (data == nullptr) {
            return false;
        }
        const uint32_t count = *reinterpret_cast<const uint32_t *>(data);
        if (index >= count) {
            return false;
        }
        const uint8_t *entry = data + 0x10 + (static_cast<size_t>(index) * 0x10);
        if (outR != nullptr) {
            *outR = *reinterpret_cast<const uint32_t *>(entry + 0x0);
        }
        if (outG != nullptr) {
            *outG = *reinterpret_cast<const uint32_t *>(entry + 0x4);
        }
        if (outB != nullptr) {
            *outB = *reinterpret_cast<const uint32_t *>(entry + 0x8);
        }
        return true;
    }

protected:
    uint8_t _ioaccel_opaque_IOAccelDisplayPipeGammaTable2[16];
};

class IOAccelDisplayPipePreCSCLinearizationVID {
public:
    uint32_t getPlane() const;
    uint64_t getType() const;
    uint64_t getConfigurationID() const;
};

class IOAccelDisplayPipeTransaction2 : public OSObject {
    OSDeclareDefaultStructors(IOAccelDisplayPipeTransaction2);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual void _RESERVEDIOAccelDisplayPipeTransaction0();
    virtual void _RESERVEDIOAccelDisplayPipeTransaction1();
    virtual void _RESERVEDIOAccelDisplayPipeTransaction2();
    virtual void _RESERVEDIOAccelDisplayPipeTransaction3();
    virtual void _RESERVEDIOAccelDisplayPipeTransaction4();
    virtual void _RESERVEDIOAccelDisplayPipeTransaction5();
    virtual void _RESERVEDIOAccelDisplayPipeTransaction6();
    virtual void _RESERVEDIOAccelDisplayPipeTransaction7();

    IOAccelResource2 *getPlaneResource(unsigned int plane, unsigned int buffer) const;
    IOSurface *getPlaneIOSurface(unsigned int plane, unsigned int buffer) const;
    uint32_t getTransactionID() const;
    uint64_t getTransactionDirtyBits() const;
    uint32_t getTransactionOptions() const;
    uint32_t getPlaneTransactionOptions(unsigned int plane) const;
    uint64_t getTimeStamp() const;
    const IOAccelDisplayPipePreCSCLinearizationVID *getPipePreCSCLinearizationVID() const;
    IOAccelDisplayPipeGammaTable2 *getPipePreGammaTable() const;
    IOAccelDisplayPipeGammaTable2 *getPipePostGammaTable() const;
    IOAccelDisplayPipeGammaTable2 *getPlaneGammaTable(unsigned int plane) const;

    // Read IEEE-754 float bits directly from transaction storage to avoid XMM/SSE usage in kernel mode.
    bool readPlaneSrcRectBits(unsigned int plane, uint32_t outBits[4]) const {
        if (plane >= 2U || outBits == nullptr) {
            return false;
        }
        const auto *data = *reinterpret_cast<const uint8_t *const *>(reinterpret_cast<const uint8_t *>(this) + 0x38);
        if (data == nullptr) {
            return false;
        }
        const auto *src = reinterpret_cast<const uint32_t *>(data + 0x48 + (static_cast<size_t>(plane) * 0x70));
        outBits[0] = src[0];
        outBits[1] = src[1];
        outBits[2] = src[2];
        outBits[3] = src[3];
        return true;
    }

    bool readPlaneDstRectBits(unsigned int plane, uint32_t outBits[4]) const {
        if (plane >= 2U || outBits == nullptr) {
            return false;
        }
        const auto *data = *reinterpret_cast<const uint8_t *const *>(reinterpret_cast<const uint8_t *>(this) + 0x38);
        if (data == nullptr) {
            return false;
        }
        const auto *dst = reinterpret_cast<const uint32_t *>(data + 0x58 + (static_cast<size_t>(plane) * 0x70));
        outBits[0] = dst[0];
        outBits[1] = dst[1];
        outBits[2] = dst[2];
        outBits[3] = dst[3];
        return true;
    }

    bool readPipeColorMatrixBits(uint32_t outBits[12]) const {
        if (outBits == nullptr) {
            return false;
        }
        const auto *data = *reinterpret_cast<const uint8_t *const *>(reinterpret_cast<const uint8_t *>(this) + 0x38);
        if (data == nullptr) {
            return false;
        }
        const auto *mat = reinterpret_cast<const uint32_t *>(data + 0x108);
        for (uint32_t i = 0; i < 12U; ++i) {
            outBits[i] = mat[i];
        }
        return true;
    }

protected:
    uint8_t _ioaccel_opaque_IOAccelDisplayPipeTransaction2[424];
};
static_assert(sizeof(IOAccelDisplayPipeTransaction2) == 440, "ABI sizeof mismatch for IOAccelDisplayPipeTransaction2");

class IOAccelShared2 : public OSObject {
    OSDeclareDefaultStructors(IOAccelShared2);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;

    virtual bool init(IOGraphicsAccelerator2 *, task *);
    virtual void describeDriverAllocations(IOAccelAllocationInfo *);
    virtual void scrubEvents();
    virtual void orphanClientMappings(OSSet *);
    virtual void _RESERVEDIOAccelShared0();
    virtual void _RESERVEDIOAccelShared1();
    virtual void _RESERVEDIOAccelShared2();
    virtual void _RESERVEDIOAccelShared3();
    virtual void _RESERVEDIOAccelShared4();
    virtual void _RESERVEDIOAccelShared5();

protected:
    uint8_t _ioaccel_opaque_IOAccelShared2[296];
};
static_assert(sizeof(IOAccelShared2) == 312, "ABI sizeof mismatch for IOAccelShared2");

class IOAccelSharedUserClient2 : public IOUserClient {
    OSDeclareDefaultStructors(IOAccelSharedUserClient2);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual bool requestTerminate(IOService *provider, IOOptionBits options) APPLE_KEXT_OVERRIDE;
    virtual bool didTerminate(IOService *provider, IOOptionBits options, bool *defer) APPLE_KEXT_OVERRIDE;
    virtual IOReturn externalMethod(uint32_t selector,
                                    IOExternalMethodArguments *arguments,
                                    IOExternalMethodDispatch *dispatch = NULL,
                                    OSObject *target = NULL,
                                    void *reference = NULL) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientClose(void) APPLE_KEXT_OVERRIDE;
    virtual IOReturn connectClient(IOUserClient *client) APPLE_KEXT_OVERRIDE;
    virtual IOExternalMethod *getTargetAndMethodForIndex(IOService **targetP, UInt32 index) APPLE_KEXT_OVERRIDE;
    virtual void _RESERVEDIOAccelSharedUserClient0();
    virtual void _RESERVEDIOAccelSharedUserClient1();
    virtual void _RESERVEDIOAccelSharedUserClient2();
    virtual void _RESERVEDIOAccelSharedUserClient3();
    virtual void _RESERVEDIOAccelSharedUserClient4();
    virtual void _RESERVEDIOAccelSharedUserClient5();
    virtual void sharedStart();
    virtual void sharedStop();

protected:
    uint8_t _ioaccel_opaque_IOAccelSharedUserClient2[144];
};
static_assert(sizeof(IOAccelSharedUserClient2) == 360, "ABI sizeof mismatch for IOAccelSharedUserClient2");

class IOAccelResource2 : public OSObject {
    OSDeclareAbstractStructors(IOAccelResource2);

public:
    virtual void retain() const APPLE_KEXT_OVERRIDE;
    virtual void release() const APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual int getRetainCount() const APPLE_KEXT_OVERRIDE {
        return *reinterpret_cast<const int *>(reinterpret_cast<const uint8_t *>(this) + 0x2c);
    }

    virtual bool initSurfaceBuffer(
        IOAccelSurface *, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int);
    virtual bool allocMemory(IOAccelShared2 *);
    virtual void allocDataBufferMemory(IOAccelShared2 *, bool, unsigned int);
    virtual IOAccelSysMemory *allocFallbackMemory();
    virtual bool init(IOGraphicsAccelerator2 *, IOAccelShared2 *, unsigned int);
    virtual bool initialize(IOAccelNewResourceArgs *, unsigned long long);
    virtual bool initClientShared(IOAccelClientSharedRO *, IOAccelClientSharedRW *);
    virtual void termClientShared(IOAccelClientSharedRO *, IOAccelClientSharedRW *);
    virtual void copyResourcePrivate(IOAccelResourcePrivate *);
    virtual void sharedRelease(IOAccelShared2 *);
    virtual void dirtyLevel(unsigned int, unsigned int);
    virtual bool prepare();
    virtual void complete();
    virtual void load();
    virtual void unload();
    virtual IOReturn addToChannel(IOAccelChannel2 *, unsigned int);
    virtual void removeFromChannel(IOAccelChannel2 *);
    virtual bool fallback();
    virtual bool getResourceInfo(IOAccelGetResourceInfoReturnData *, unsigned int *);
    virtual void pageon(IOAccelEvent *, bool) {}
    virtual void pageon(IOAccelEvent *ev, bool b, unsigned long long) { pageon(ev, b); }
    virtual void pageoff(IOAccelEvent *, bool, bool *) {}
    virtual void pageoff(IOAccelEvent *ev, bool b, bool *out, unsigned long long) { pageoff(ev, b, out); }
    virtual void rebuildPagingBuffer() = 0;
    virtual void *getMemoryAllocParameter() { return nullptr; }
    virtual uint64_t getLevelOffset(unsigned char, unsigned char, int *) = 0;
    virtual uint64_t getBackingLevelOffset(unsigned char, unsigned char, int *) = 0;
    virtual void calculateIOSurfaceDeviceCacheVRAMBytes(unsigned long long *, unsigned long long *) = 0;
    virtual bool addToAperture() = 0;
    virtual void removeFromAperture() = 0;
    virtual IOMemoryDescriptor *getApertureMemoryDescriptor(unsigned long long *) = 0;
    virtual void dirtyFaceLevels(unsigned int, unsigned int);
    virtual void dirtyBufferRange(unsigned int, unsigned int);
    virtual void zeroVidMemory(IOAccelEvent *, unsigned long long);
    virtual void scrubEvents();
    virtual void dirtyBufferRange(unsigned long long, unsigned long long);
    virtual void dirtyVendorCommand(unsigned int, unsigned long long);
    virtual void _RESERVEDIOAccelResource2();
    virtual void _RESERVEDIOAccelResource3();
    virtual void _RESERVEDIOAccelResource4();
    virtual void _RESERVEDIOAccelResource5();
    virtual void pageoffIfNeeded(unsigned int, unsigned int);
    virtual void pageonIfNeeded();
    virtual void gartEvent();

    bool allocBackingMemory();

protected:
    uint8_t _ioaccel_opaque_IOAccelResource2[368];
};
static_assert(sizeof(IOAccelResource2) == 384, "ABI sizeof mismatch for IOAccelResource2");

class IOAccelMemory : public OSObject {
    OSDeclareAbstractStructors(IOAccelMemory);

public:
    virtual void release() const APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;

    virtual bool init(IOGraphicsAccelerator2 *);
    virtual uint64_t getLength() const {
        return *reinterpret_cast<const uint64_t *>(reinterpret_cast<const uint8_t *>(this) + 0x40);
    }
    virtual uint64_t getDirtySize() const = 0;
    virtual uint64_t getResidentSize() const = 0;
    virtual IOAccelMemoryMap *createMappingInTask(IOAccelTask *, unsigned int);
    virtual IOAccelMemoryMap *createMappingInTaskAtAddressLength(IOAccelTask *,
                                                                 unsigned int,
                                                                 unsigned long long,
                                                                 unsigned long long);
    virtual bool prepare();
    virtual void complete();
    virtual uint64_t getPhysicalSegment(unsigned long long, unsigned long long *) = 0;
    virtual IOReturn setPurgeable(unsigned int, unsigned int *) = 0;
    virtual void setTag(unsigned int) = 0;
    virtual unsigned int getTag() = 0;
    virtual bool matchForReuse(void *, unsigned long long) = 0;
    virtual void _RESERVEDIOAccelMemory0();
    virtual void _RESERVEDIOAccelMemory1();
    virtual void _RESERVEDIOAccelMemory2();
    virtual void _RESERVEDIOAccelMemory3();
    virtual void _RESERVEDIOAccelMemory4();
    virtual void _RESERVEDIOAccelMemory5();
    virtual bool wire() = 0;
    virtual void unwire() = 0;
    virtual void orphanIt();
    virtual void unorphanIt(IOAccelShared2 *);
    virtual void increment_wire_count() = 0;
    virtual void decrement_wire_count() = 0;

    void finishAllEvent();
    void pruneOrphanedMappings();
    void clearFlags(unsigned int);
    bool redirectActiveMappings(IOAccelMemory *);
    unsigned int getPrepareCount() const;

protected:
    uint8_t _ioaccel_opaque_IOAccelMemory[160];
};
static_assert(sizeof(IOAccelMemory) == 176, "ABI sizeof mismatch for IOAccelMemory");

// IOAccelConfig capability bits, mirrored in the accelerator's flags word.
static constexpr uint32_t kAccelConfigReuseVidMemory = 1U << 28;
static constexpr uint32_t kAccelConfigKeepVidMappings = 1U << 29;
// IOAccelMemory::clearFlags() arguments.
static constexpr uint32_t kAccelMemReusable = 1U << 0;
static constexpr uint32_t kAccelMemKeepMappings = 1U << 1;

// Embedded in IOGraphicsAccelerator2 once for system memory and once for video memory. Its first member is the vtable.
class IOAccelOrphanedMemoryPool {
public:
    void pruneReusableOrphanedMemory();

    void *_vtable;
    IOGraphicsAccelerator2 *_accel;
    uint32_t _maxAge; // In collector ticks; 0 expires at once.
    uint8_t _opaque0[52];
    uint64_t _limitBytes;
    uint64_t _reusableBytes;
    uint8_t _opaque1[16];

    IOAccelOrphanedMemoryPool() = delete;
};
static_assert(sizeof(IOAccelOrphanedMemoryPool) == 0x68, "ABI sizeof mismatch for IOAccelOrphanedMemoryPool");
static_assert(__builtin_offsetof(IOAccelOrphanedMemoryPool, _maxAge) == 0x10, "ABI offset mismatch");
static_assert(__builtin_offsetof(IOAccelOrphanedMemoryPool, _limitBytes) == 0x48, "ABI offset mismatch");
static constexpr size_t kAccelSysPoolOff = 0xB60;
static constexpr size_t kAccelVidPoolOff = 0xBC8;
static constexpr size_t kAccelConfigFlagsOff = 0xC90;

class IOAccelSysMemory : public IOAccelMemory {
    OSDeclareAbstractStructors(IOAccelSysMemory);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool init(IOGraphicsAccelerator2 *) APPLE_KEXT_OVERRIDE;
    virtual uint64_t getDirtySize() const APPLE_KEXT_OVERRIDE;
    virtual uint64_t getResidentSize() const APPLE_KEXT_OVERRIDE;
    virtual void complete() APPLE_KEXT_OVERRIDE;
    virtual uint64_t getPhysicalSegment(unsigned long long, unsigned long long *) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setPurgeable(unsigned int, unsigned int *) APPLE_KEXT_OVERRIDE;
    virtual void setTag(unsigned int tag) APPLE_KEXT_OVERRIDE {
        void *md = *reinterpret_cast<void *const *>(reinterpret_cast<const uint8_t *>(this) + 0xd0);
        if (md != nullptr) {
            using SetTagFn = void (*)(void *, unsigned int);
            (*reinterpret_cast<const SetTagFn *const *>(md))[0x1d0 / sizeof(void *)](md, tag);
        }
    }
    virtual unsigned int getTag() APPLE_KEXT_OVERRIDE {
        void *md = *reinterpret_cast<void *const *>(reinterpret_cast<const uint8_t *>(this) + 0xd0);
        if (md == nullptr) {
            return 0;
        }
        using GetTagFn = unsigned int (*)(void *);
        return (*reinterpret_cast<const GetTagFn *const *>(md))[0x1d8 / sizeof(void *)](md);
    }
    virtual bool matchForReuse(void *, unsigned long long) APPLE_KEXT_OVERRIDE;
    virtual bool wire() APPLE_KEXT_OVERRIDE;
    virtual void unwire() APPLE_KEXT_OVERRIDE;
    virtual void orphanIt() APPLE_KEXT_OVERRIDE;
    virtual void unorphanIt(IOAccelShared2 *) APPLE_KEXT_OVERRIDE;
    virtual void increment_wire_count() APPLE_KEXT_OVERRIDE;
    virtual void decrement_wire_count() APPLE_KEXT_OVERRIDE;

    virtual void _RESERVEDIOAccelSysMemory0();
    virtual void _RESERVEDIOAccelSysMemory1();
    virtual void _RESERVEDIOAccelSysMemory2();
    virtual void _RESERVEDIOAccelSysMemory3();
    virtual void _RESERVEDIOAccelSysMemory4();
    virtual void _RESERVEDIOAccelSysMemory5();

protected:
    uint8_t _ioaccel_opaque_IOAccelSysMemory[232];
};
static_assert(sizeof(IOAccelSysMemory) == 408, "ABI sizeof mismatch for IOAccelSysMemory");

class IOAccelVidMemory : public IOAccelMemory {
    OSDeclareAbstractStructors(IOAccelVidMemory);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual uint64_t getDirtySize() const APPLE_KEXT_OVERRIDE;
    virtual uint64_t getResidentSize() const APPLE_KEXT_OVERRIDE;
    virtual bool prepare() APPLE_KEXT_OVERRIDE;
    virtual void complete() APPLE_KEXT_OVERRIDE;
    virtual IOReturn setPurgeable(unsigned int, unsigned int *) APPLE_KEXT_OVERRIDE;
    virtual void setTag(unsigned int tag) APPLE_KEXT_OVERRIDE {
        *reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(this) + 0xc0) = tag;
    }
    virtual unsigned int getTag() APPLE_KEXT_OVERRIDE {
        return *reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(this) + 0xc0);
    }
    virtual bool matchForReuse(void *, unsigned long long) APPLE_KEXT_OVERRIDE;
    virtual bool wire() APPLE_KEXT_OVERRIDE;
    virtual void unwire() APPLE_KEXT_OVERRIDE;
    virtual void orphanIt() APPLE_KEXT_OVERRIDE;
    virtual void unorphanIt(IOAccelShared2 *) APPLE_KEXT_OVERRIDE;
    virtual void increment_wire_count() APPLE_KEXT_OVERRIDE;
    virtual void decrement_wire_count() APPLE_KEXT_OVERRIDE;

    virtual bool init(IOGraphicsAccelerator2 *, IOAccelShared2 *, IOAccelResource2 *, unsigned long long, void *);
    virtual bool allocPhysical() = 0;
    virtual void deallocPhysical() = 0;
    virtual void _RESERVEDIOAccelVidMemory0();
    virtual void _RESERVEDIOAccelVidMemory1();
    virtual void _RESERVEDIOAccelVidMemory2();
    virtual void _RESERVEDIOAccelVidMemory3();
    virtual void _RESERVEDIOAccelVidMemory4();
    virtual void _RESERVEDIOAccelVidMemory5();

    bool requirePageoff();

protected:
    uint8_t _ioaccel_opaque_IOAccelVidMemory[96];
};
static_assert(sizeof(IOAccelVidMemory) == 272, "ABI sizeof mismatch for IOAccelVidMemory");

class IOAccelMemoryMap : public OSObject {
    OSDeclareAbstractStructors(IOAccelMemoryMap);

public:
    virtual void release() const APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;

    virtual bool init(IOGraphicsAccelerator2 *, IOAccelTask *, IOAccelMemory *, unsigned int);
    virtual bool matchOptionBits(unsigned int) { return true; }
    virtual uint64_t getGPUVirtualAddress();
    virtual uint64_t getGPUVirtualAddressForUserProcess();
    virtual bool prepare();
    virtual void complete();
    virtual bool compatibleWith(IOAccelMemoryMap *);
    virtual bool allocGPUVirtualAddress();
    virtual bool reserveGPUVirtualAddress(unsigned long long, unsigned long long);
    virtual void freeGPUVirtualAddress();
    virtual uint64_t getLength() const {
        const void *mem = *reinterpret_cast<const void *const *>(reinterpret_cast<const uint8_t *>(this) + 0x18);
        if (!mem) {
            return 0;
        }
        using Fn = uint64_t (*)(const void *);
        return (*reinterpret_cast<const Fn *const *>(mem))[0x120 / sizeof(void *)](mem);
    }
    virtual bool commitIntoGPUPageTable() = 0;
    virtual void releaseFromGPUPageTable() = 0;
    virtual void updateGPUPageTable() = 0;
    virtual uint64_t getGPUVirtualAddressLengthForUserProcess();
    virtual uint64_t getAssignedGPUVirtualAddressLength() const;
    virtual void _RESERVEDIOAccelMemoryMap1();
    virtual void _RESERVEDIOAccelMemoryMap2();
    virtual void _RESERVEDIOAccelMemoryMap3();
    virtual void _RESERVEDIOAccelMemoryMap4();
    virtual void _RESERVEDIOAccelMemoryMap5();
    virtual bool redirect(IOAccelMemory *);

    unsigned int getPrepareCount() const;
    bool commit_pte();
    void release_pte();

protected:
    uint8_t _ioaccel_opaque_IOAccelMemoryMap[264];
};
static_assert(sizeof(IOAccelMemoryMap) == 280, "ABI sizeof mismatch for IOAccelMemoryMap");

class IOAccelTask : public OSObject {
    OSDeclareDefaultStructors(IOAccelTask);

public:
    virtual void release() const APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;

    virtual bool init(IOGraphicsAccelerator2 *, unsigned int, IORangeAllocator **);
    virtual void freeToAllocGPUAddress(IOAccelMemoryMap *);
    virtual void freeAllGPUMappings();
    virtual void freeAllSysMemoryMappings();
    virtual void freeAllVidMemoryMappings();
    virtual uint64_t allocate(IOAccelMemoryMap const *);
    virtual void deallocate(IOAccelMemoryMap const *, unsigned long long);
    virtual IOReturn reserve(unsigned int, unsigned long long, unsigned long long);
    virtual void describeDriverAllocations(IOAccelAllocationInfo *);
    virtual void _RESERVEDIOAccelTask0();
    virtual void _RESERVEDIOAccelTask1();
    virtual void _RESERVEDIOAccelTask2();
    virtual void _RESERVEDIOAccelTask3();
    virtual void _RESERVEDIOAccelTask4();
    virtual void _RESERVEDIOAccelTask5();
    virtual void freeWaitToAllocGPUAddress(IOAccelMemoryMap *, bool);

protected:
    uint8_t _ioaccel_opaque_IOAccelTask[584];
};
static_assert(sizeof(IOAccelTask) == 600, "ABI sizeof mismatch for IOAccelTask");

class IOAccelContext2 : public IOAccelSubmitter2 {
    OSDeclareDefaultStructors(IOAccelContext2);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual bool finalize(IOOptionBits options) APPLE_KEXT_OVERRIDE;
    virtual bool attach(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual IOReturn externalMethod(uint32_t selector,
                                    IOExternalMethodArguments *arguments,
                                    IOExternalMethodDispatch *dispatch = NULL,
                                    OSObject *target = NULL,
                                    void *reference = NULL) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientClose(void) APPLE_KEXT_OVERRIDE;
    virtual IOReturn connectClient(IOUserClient *client) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientMemoryForType(UInt32 type,
                                         IOOptionBits *options,
                                         IOMemoryDescriptor **memory) APPLE_KEXT_OVERRIDE;
    virtual IOExternalMethod *getTargetAndMethodForIndex(IOService **targetP, UInt32 index) APPLE_KEXT_OVERRIDE;
    virtual task *getOwningTask() const APPLE_KEXT_OVERRIDE {
        return *reinterpret_cast<task *const *>(reinterpret_cast<const uint8_t *>(this) + 0x578);
    }
    virtual IOAccelTask *getGPUTask() const APPLE_KEXT_OVERRIDE {
        return *reinterpret_cast<IOAccelTask *const *>(reinterpret_cast<const uint8_t *>(this) + 0x598);
    }
    virtual int getOwningTaskPid() const APPLE_KEXT_OVERRIDE {
        return *reinterpret_cast<const int *>(reinterpret_cast<const uint8_t *>(this) + 0x580);
    }
    virtual void affectedByHardwareReset(bool, unsigned int) APPLE_KEXT_OVERRIDE;
    virtual bool shouldHardwareCommandNooped() APPLE_KEXT_OVERRIDE;
    virtual void orphanClientMappings(OSSet *) APPLE_KEXT_OVERRIDE;

    bool lookupResource(unsigned int, void **) const;
    void setContextError(unsigned int);

    virtual bool contextStart();
    virtual void contextStop();
    virtual void getDataBufferLimits();
    virtual void context_finish();
    virtual bool initSidebandBufferHeader(IOAccelSidebandBufferHeader *, unsigned long long, unsigned long long);
    virtual void processSidebandBuffer(IOAccelCommandDescriptor *, bool);
    virtual void processSidebandToken(IOAccelCommandStreamInfo &);
    virtual void discardSidebandToken(IOAccelCommandStreamInfo &);
    virtual void postTokenSanityCheck(IOAccelCommandStreamInfo &) {}
    virtual void processDataBuffers(unsigned int);
    virtual IOReturn beginCommandStream(IOAccelCommandStreamInfo &);
    virtual IOReturn endCommandStream(IOAccelCommandStreamInfo &);
    virtual IOReturn bindResource(
        IOAccelCommandStreamInfo &, IOAccelResource2 *, bool, IOAccelChannel2 *, unsigned int, bool);
    virtual void unbindResource(IOAccelCommandStreamInfo &, IOAccelResource2 *, IOAccelChannel2 *);
    virtual void compactCurrentVidMemory();
    virtual void prepareResources(IOAccelResource2 **, int);
    virtual void compactCurrentMappings(IOAccelMemoryMap *);
    virtual void getDataBuffer(IOAccelContextGetDataBufferIn *,
                               IOAccelContextGetDataBufferOut *,
                               IOAccelResourcePrivate *,
                               unsigned long long);
    virtual void allocOneDataBuffer(bool, unsigned int);
    virtual void getDataBufferPrivate(IOAccelResource2 *, IOAccelResourcePrivate *, unsigned long long) {}
    virtual IOReturn validateDataBuffer(unsigned long long, IOBufferMemoryDescriptor *, IOAccelResource2 *) {
        return kIOReturnSuccess;
    }
    virtual IOReturn populateContextConfig(IOAccelContextConfig *);
    virtual void addDataBufferToChannel(IOAccelResource2 *, unsigned int);
    virtual void removeDataBufferFromChannel(IOAccelResource2 *, unsigned int);
    virtual void removeCurrentResourceFromChannel(IOAccelResource2 *, unsigned int);
    virtual void invalidate() {}
    virtual uint32_t getFrameDelimiter() { return 0; }
    virtual bool canSubmitCommandBuffer();
    virtual void pauseSubmitCommandBuffer();
    virtual void getPriorityInfo();
    virtual void _RESERVEDIOAccelContext0();
    virtual void _RESERVEDIOAccelContext1();
    virtual void _RESERVEDIOAccelContext2();
    virtual void _RESERVEDIOAccelContext3();
    virtual void _RESERVEDIOAccelContext4();
    virtual void _RESERVEDIOAccelContext5();
    virtual void getSurfaceReqBits() const;
    virtual bool requiresBackingStore() const;
    virtual void set_compatible_surface_mode(unsigned long long *, unsigned long long, unsigned int);
    virtual void removeSurface();
    virtual bool allowsExclusiveMode() const;
    virtual bool isTripleBuffered() const;
    virtual void contextModeBits() const;
    virtual void describeDriverAllocations(IOAccelAllocationInfo *);

protected:
    uint8_t _ioaccel_opaque_IOAccelContext2[2880];
};
static_assert(sizeof(IOAccelContext2) == 4264, "ABI sizeof mismatch for IOAccelContext2");

class IOAccelVideoContext2 : public IOAccelContext2 {
    OSDeclareDefaultStructors(IOAccelVideoContext2);

public:
    virtual bool contextStart() APPLE_KEXT_OVERRIDE;
    virtual void contextStop() APPLE_KEXT_OVERRIDE;
    virtual void processSidebandToken(IOAccelCommandStreamInfo &) APPLE_KEXT_OVERRIDE;
    virtual void discardSidebandToken(IOAccelCommandStreamInfo &) APPLE_KEXT_OVERRIDE;
    virtual void processDataBuffers(unsigned int) APPLE_KEXT_OVERRIDE;

    virtual void _RESERVEDIOAccelVideoContext0();
    virtual void _RESERVEDIOAccelVideoContext1();
    virtual void _RESERVEDIOAccelVideoContext2();
    virtual void _RESERVEDIOAccelVideoContext3();
    virtual void _RESERVEDIOAccelVideoContext4();
    virtual void _RESERVEDIOAccelVideoContext5();

protected:
    uint8_t _ioaccel_opaque_IOAccelVideoContext2[64];
};
static_assert(sizeof(IOAccelVideoContext2) == 4328, "ABI sizeof mismatch for IOAccelVideoContext2");

class IOAccelSurface : public IOUserClient {
    OSDeclareAbstractStructors(IOAccelSurface);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual bool requestTerminate(IOService *provider, IOOptionBits options) APPLE_KEXT_OVERRIDE;
    virtual bool didTerminate(IOService *provider, IOOptionBits options, bool *defer) APPLE_KEXT_OVERRIDE;
    virtual IOReturn externalMethod(uint32_t selector,
                                    IOExternalMethodArguments *arguments,
                                    IOExternalMethodDispatch *dispatch = NULL,
                                    OSObject *target = NULL,
                                    void *reference = NULL) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientClose(void) APPLE_KEXT_OVERRIDE;
    virtual IOExternalMethod *getTargetAndMethodForIndex(IOService **targetP, UInt32 index) APPLE_KEXT_OVERRIDE;
    virtual void _ioaccel_pure_slot_300() = 0;
    virtual void _ioaccel_pure_slot_301() = 0;
    virtual void _ioaccel_pure_slot_302() = 0;
    virtual void surfaceStart();
    virtual void surfaceStop();
    virtual void isSurfaceSizeSupported(short, short);
    virtual void _ioaccel_pure_slot_306() = 0;
    virtual void _ioaccel_pure_slot_307() = 0;
    virtual void orphanClientMappings(OSSet *);
    virtual void _RESERVEDIOAccelSurface0();
    virtual void _RESERVEDIOAccelSurface1();
    virtual void _RESERVEDIOAccelSurface2();
    virtual void _RESERVEDIOAccelSurface3();
    virtual void _RESERVEDIOAccelSurface4();
    virtual void _RESERVEDIOAccelSurface5();
    virtual void update_shape();
    virtual void prune_buffers();
    virtual void reset_req_bits();
    virtual void set_scaling(unsigned int, IOAccelSurfaceScaling *);
    virtual void add_context_to_list(IOAccelContext2 *);
    virtual void remove_context_from_list(IOAccelContext2 *);
    virtual void set_id_mode(unsigned int, unsigned int);
    virtual void set_shape(eIOAccelSurfaceShapeBits, unsigned int, IOAccelDeviceRegion *, unsigned long long);
    virtual void set_shape_backing_length_ext(eIOAccelSurfaceShapeBits,
                                              unsigned int,
                                              unsigned long long,
                                              unsigned int,
                                              unsigned long long,
                                              IOAccelDeviceRegion *,
                                              unsigned long long);
    virtual void surface_lock_options(eLockType, unsigned int, IOAccelSurfaceInformation *, unsigned long long);
    virtual void surface_unlock_options(eLockType, unsigned int);
    virtual void surface_control_with_lock(unsigned int, unsigned int, unsigned int *);

protected:
    uint8_t _ioaccel_opaque_IOAccelSurface[4704];
};
static_assert(sizeof(IOAccelSurface) == 4920, "ABI sizeof mismatch for IOAccelSurface");

class IOAccelDevice2 : public IOUserClient {
    OSDeclareDefaultStructors(IOAccelDevice2);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual bool requestTerminate(IOService *provider, IOOptionBits options) APPLE_KEXT_OVERRIDE;
    virtual bool didTerminate(IOService *provider, IOOptionBits options, bool *defer) APPLE_KEXT_OVERRIDE;
    virtual IOReturn externalMethod(uint32_t selector,
                                    IOExternalMethodArguments *arguments,
                                    IOExternalMethodDispatch *dispatch = NULL,
                                    OSObject *target = NULL,
                                    void *reference = NULL) APPLE_KEXT_OVERRIDE;
    virtual IOReturn clientClose(void) APPLE_KEXT_OVERRIDE;
    virtual IOExternalMethod *getTargetAndMethodForIndex(IOService **targetP, UInt32 index) APPLE_KEXT_OVERRIDE;
    virtual void deviceStart();
    virtual void deviceStop();
    virtual void orphanClientMappings(OSSet *);
    virtual void _RESERVEDIOAccelDevice0();
    virtual void _RESERVEDIOAccelDevice1();
    virtual void _RESERVEDIOAccelDevice2();
    virtual void _RESERVEDIOAccelDevice3();
    virtual void _RESERVEDIOAccelDevice4();
    virtual void _RESERVEDIOAccelDevice5();

protected:
    uint8_t _ioaccel_opaque_IOAccelDevice2[176];
};
static_assert(sizeof(IOAccelDevice2) == 392, "ABI sizeof mismatch for IOAccelDevice2");

class IOAccelSegmentResourceList : public OSObject {
    OSDeclareDefaultStructors(IOAccelSegmentResourceList);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;

    virtual bool initWithSharedResourceList(IOAccelShared2 *, IOAccelSegmentResourceListHeader const *);
    virtual bool prepare();
    virtual void complete();
    virtual bool initWithSharedResourceList(IOAccelShared2 *,
                                            IOAccelSegmentResourceListHeader const *,
                                            IOAccelDeviceShmem *);
    virtual void _RESERVEDIOAccelSegmentResourceList0();
    virtual void _RESERVEDIOAccelSegmentResourceList1();
    virtual void _RESERVEDIOAccelSegmentResourceList2();
    virtual void _RESERVEDIOAccelSegmentResourceList3();
    virtual void _RESERVEDIOAccelSegmentResourceList4();
    virtual void _RESERVEDIOAccelSegmentResourceList5();

    uint32_t getResourceCount() const {
        return *reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(this) + 0x0c);
    }
    IOAccelResource2 *const *getResources() const {
        return *reinterpret_cast<IOAccelResource2 *const *const *>(reinterpret_cast<const uint8_t *>(this) + 0x10);
    }

protected:
    uint8_t _ioaccel_opaque_IOAccelSegmentResourceList[72];
};
static_assert(sizeof(IOAccelSegmentResourceList) == 88, "ABI sizeof mismatch for IOAccelSegmentResourceList");

class IOAccelStatistics2 : public OSObject {
    OSDeclareDefaultStructors(IOAccelStatistics2);

public:
    virtual void free() APPLE_KEXT_OVERRIDE;

    virtual bool init(IOGraphicsAccelerator2 *);
    virtual void writePerformanceStats(OSDictionary *, bool);
    virtual void writeInternalStats(OSDictionary *, bool);
    virtual void setupIOReporters();
    virtual void setupChannels();
    virtual IOReturn configureReport(IOReportChannelList *, unsigned int, void *, void *);
    virtual IOReturn updateReport(IOReportChannelList *, unsigned int, void *, void *);
    virtual void _RESERVEDIOAccelStatistics0();
    virtual void _RESERVEDIOAccelStatistics1();
    virtual void _RESERVEDIOAccelStatistics2();
    virtual void _RESERVEDIOAccelStatistics3();
    virtual void _RESERVEDIOAccelStatistics4();
    virtual void _RESERVEDIOAccelStatistics5();

protected:
    uint8_t _ioaccel_opaque_IOAccelStatistics2[88];
};
static_assert(sizeof(IOAccelStatistics2) == 104, "ABI sizeof mismatch for IOAccelStatistics2");

#endif
