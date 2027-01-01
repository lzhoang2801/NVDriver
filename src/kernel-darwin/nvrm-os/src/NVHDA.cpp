//
// NVHDA.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <IOKit/IOCommandGate.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOMapper.h>
#include <IOKit/IOMessage.h>
#include <kern/clock.h>
#include "NVRMOpen/NVRMOpenInternal.hpp"
#include "NVRMOpen/NVHDASink.hpp"

// Use the system audio headers for the high-resolution IOAudioEngine vtable slots.
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-W#warnings"
#include <IOAudioTypes.h>
#include <IOAudioDefines.h>
#include <IOAudioEngine.h>
#include <IOAudioEngineUserClient.h>
#include <IOAudioStream.h>
#include <IOAudioDevice.h>
#include <IOAudioBlitterLibDispatch.h>

namespace HDA {
enum Register : unsigned {
    GCAP = 0x00,
    GCTL = 0x08,
    STATESTS = 0x0e,
    INTCTL = 0x20,
    INTSTS = 0x24,
    CORBLBASE = 0x40,
    CORBUBASE = 0x44,
    CORBWP = 0x48,
    CORBRP = 0x4a,
    CORBCTL = 0x4c,
    CORBSIZE = 0x4e,
    RIRBLBASE = 0x50,
    RIRBUBASE = 0x54,
    RIRBWP = 0x58,
    RINTCNT = 0x5a,
    RIRBCTL = 0x5c,
    RIRBSTS = 0x5d,
    RIRBSIZE = 0x5e,
    SD = 0x80,
    Stride = 0x20,
    CTL = 0,
    TAG = 2,
    STS = 3,
    LPIB = 4,
    CBL = 8,
    LVI = 12,
    FIFOS = 0x10,
    FMT = 0x12,
    BDPL = 0x18,
    BDPU = 0x1c
};

enum Verb : unsigned {
    Parameter = 0xf00,
    Connection = 0xf02,
    Sense = 0xf09,
    DIPSize = 0xf2e,
    ELD = 0xf2f,
    SetFormat = 0x200,
    Select = 0x701,
    Power = 0x705,
    Stream = 0x706,
    PinControl = 0x707,
    Unsolicited = 0x708,
    Digital = 0x70d,
    Channels = 0x72d,
    DIPIndex = 0x730,
    DIPData = 0x731,
    DIPTransmit = 0x732,
    ChannelSlot = 0x734,
    DeviceSelect = 0x735
};

enum ParameterID : unsigned {
    Vendor = 0,
    Nodes = 4,
    GroupType = 5,
    Widget = 9,
    PCM = 10,
    Formats = 11,
    PinCaps = 12,
    Connections = 14
};

static constexpr uint32_t kControllerReset = 1;
static constexpr uint32_t kUnsolicited = 1 << 8;
static constexpr uint32_t kGlobalIRQ = 1U << 31;
static constexpr uint32_t kControllerIRQ = 1U << 30;
static constexpr uint16_t kPointerReset = 1 << 15;
static constexpr uint8_t kRing256 = 2;
static constexpr uint8_t kRingDMA = 2;
static constexpr uint8_t kResponseIRQ = 1;
static constexpr uint8_t kOverrun = 4;
static constexpr uint8_t kStreamReset = 1;
static constexpr uint8_t kRun = 2;
static constexpr uint8_t kComplete = 4;
static constexpr uint8_t kErrors = 8 | 16;
static constexpr uint32_t kPresent = 1U << 31;
static constexpr uint32_t kSinkReady = kPresent | (1U << 30);
static constexpr uint32_t kDigital = 1 << 9;
static constexpr uint32_t kPowerControl = 1 << 10;
static constexpr uint32_t kFrames = 4096;
static constexpr unsigned kAlignment = 128;
static constexpr unsigned kSettleMS = 80;
// Match IOAudioFamily's maximum wait for an engine to resume.
static constexpr unsigned kResumeSeconds = 3;

struct DMA {
    IOBufferMemoryDescriptor *memory = nullptr;
    IODMACommand *command = nullptr;
    uint64_t address = 0;

    bool allocate(IOPCIDevice *pci, uint8_t bits, unsigned length) {
        memory = IOBufferMemoryDescriptor::inTaskWithOptions(
            kernel_task, kIODirectionInOut | kIOMemoryPhysicallyContiguous, length, PAGE_SIZE);
        if (!memory)
            return false;
        IOMapper *mapper = IOMapper::copyMapperForDevice(pci);
        command = IODMACommand::withSpecification(
            kIODMACommandOutputHost64, bits, length, IODMACommand::kMapped, 0, kAlignment, mapper);
        OSSafeReleaseNULL(mapper);
        if (!command || command->setMemoryDescriptor(memory) != kIOReturnSuccess)
            return false;
        UInt64 offset = 0;
        UInt32 count = 1;
        IODMACommand::Segment64 segment {};
        if (command->gen64IOVMSegments(&offset, &segment, &count) != kIOReturnSuccess ||
            count != 1 ||
            segment.fLength != length ||
            segment.fIOVMAddr % kAlignment)
            return false;
        address = segment.fIOVMAddr;
        return true;
    }

    void release() {
        if (command && command->getMemoryDescriptor())
            command->clearMemoryDescriptor();
        OSSafeReleaseNULL(command);
        OSSafeReleaseNULL(memory);
    }
};

struct Rings {
    volatile uint32_t commands[256];
    struct Response {
        uint32_t value;
        uint32_t flags;
    };
    volatile Response responses[256];
};

struct Descriptor {
    uint64_t address;
    uint32_t length;
    uint32_t interrupt;
};

static_assert(kFrames % kAlignment == 0 && sizeof(Descriptor) == 16);
static_assert(offsetof(Rings, responses) % kAlignment == 0 && sizeof(Rings::Response) == 8);
}

using namespace HDA;

class NVHDAEngine;

class NVHDADevice : public IOAudioDevice {
    OSDeclareDefaultStructors(NVHDADevice);
    friend class NVHDAEngine;

    IOPCIDevice *pci = nullptr;
    IOMemoryMap *bar = nullptr;
    IOInterruptEventSource *irq = nullptr;
    IOTimerEventSource *rescan = nullptr;
    DMA dma;
    Rings *rings = nullptr;
    uint8_t wp = 0, rp = 0, codec = 0, group = 0;
    uint8_t firstStream = 0, streamCount = 0, addressBits = 0;
    struct Pin {
        uint8_t nid;
        NVHDASink sink;
        bool needsEngine;
        bool dmaBlocked;
        AbsoluteTime eldDeadline;
    };
    Pin pins[NVKMS_KAPI_MAX_CONNECTORS] {};
    unsigned pinCount = 0;
    bool online = false;
    bool shuttingDown = false;
    enum class Recovery { Idle, Pending, Wake, AwaitingDMA, Retire };
    Recovery recovery = Recovery::Idle;
    bool memoryEnabled = false;
    AbsoluteTime scanDeadline = 0;

    template <typename T> volatile T &reg(unsigned offset) const {
        return *reinterpret_cast<volatile T *>(bar->getVirtualAddress() + offset);
    }
    bool waitBit(unsigned offset, uint8_t bit, bool set);
    bool initialize();
    void shutdown();
    void shutdownController();
    void controllerTimedOut();
    void cleanup();
    bool response(uint32_t &value);
    uint32_t verb(unsigned nid, Verb opcode, unsigned payload = 0);
    bool discover();
    bool readSink(uint8_t pin, NVHDASink &sink, bool &pending);
    bool route(NVHDAEngine *engine);
    void scheduleScan(AbsoluteTime deadline = 0);
    void retireOutputs();
    void updateOutputs();
    static void scan(OSObject *owner, IOTimerEventSource *);
    static void interrupt(OSObject *owner, IOInterruptEventSource *, int);

public:
    static IOReturn displayAudio(OSObject *owner, void *display, void *, void *, void *);
    bool initHardware(IOService *provider) override;
    void stop(IOService *provider) override;
    void systemWillShutdown(IOOptionBits specifier) override;
    IOReturn performPowerStateChange(IOAudioDevicePowerState oldState,
                                     IOAudioDevicePowerState newState,
                                     UInt32 *delay) override;
};

class NVHDAEngine : public IOAudioEngine {
    OSDeclareDefaultStructors(NVHDAEngine);
    friend class NVHDADevice;

    NVHDADevice *device = nullptr;
    DMA dma;
    NVHDASink sink {};
    NVHDAFormats formats {};
    NVHDAPCM active {};
    uint8_t allocation = 0;
    uint8_t slots[NVHDAPCM::kMaxChannels] {};
    uint8_t pin = 0, converter = 0, mux = 0, streamIndex = 0, tag = 0;
    unsigned base = 0;
    bool running = false;
    bool displayHeld = false;
    bool pausedForDisplay = false;
    bool displayReady = true;
    AbsoluteTime replayDeadline = 0;
    enum class StreamRecovery { Idle, AwaitingDMA, Retire };
    StreamRecovery streamRecovery = StreamRecovery::Idle;
    struct PendingStart {
        IOAudioEngineUserClient *client;
        PendingStart *next;
        bool cancelled;
    };
    PendingStart *starts = nullptr;

    void pauseDisplay();
    void resumeDisplay(bool ready);
    IOReturn startClient(IOAudioEngineUserClient *client) override;
    IOReturn stopClient(IOAudioEngineUserClient *client) override;

public:
    bool initHardware(IOService *provider) override;
    void free() override;
    OSString *getGlobalUniqueID() override;
    IOReturn performFormatChange(IOAudioStream *stream,
                                 const IOAudioStreamFormat *format,
                                 const IOAudioStreamFormatExtension *extension,
                                 const IOAudioSampleRate *rate) override;
    IOReturn performAudioEngineStart() override;
    IOReturn performAudioEngineStop() override;
    void performFlush() override;
    UInt32 getCurrentSampleFrame() override;
    IOReturn clipOutputSamples(const void *mix,
                               void *samples,
                               UInt32 first,
                               UInt32 frames,
                               const IOAudioStreamFormat *,
                               IOAudioStream *) override;
    IOReturn eraseOutputSamples(const void *mix,
                                void *samples,
                                UInt32 first,
                                UInt32 frames,
                                const IOAudioStreamFormat *,
                                IOAudioStream *) override;
};

OSDefineMetaClassAndStructors(NVHDADevice, IOAudioDevice);
OSDefineMetaClassAndStructors(NVHDAEngine, IOAudioEngine);

void NVRMOpenRegistry::notifyDisplayAudio(NVRMOpenAdapter *adapter, NvKmsKapiDisplay pauseDisplay) {
    auto *audio = copyDisplayAudioFunction(adapter->pciDevice);
    if (!audio)
        return;
    auto *client = audio->copyClientWithCategory(gIODefaultMatchCategoryKey);
    audio->release();
    if (auto *device = OSDynamicCast(NVHDADevice, client)) {
        if (auto *loop = device->getWorkLoop())
            loop->runAction(NVHDADevice::displayAudio, device, &pauseDisplay);
    }
    OSSafeReleaseNULL(client);
}

IOReturn NVHDADevice::displayAudio(OSObject *owner, void *display, void *, void *, void *) {
    auto *self = static_cast<NVHDADevice *>(owner);
    if (self->isInactive() || !self->audioEngines)
        return kIOReturnOffline;
    const auto target = *static_cast<NvKmsKapiDisplay *>(display);
    if (target) {
        for (unsigned i = 0; i < self->audioEngines->getCount(); ++i) {
            auto *engine = static_cast<NVHDAEngine *>(self->audioEngines->getObject(i));
            if (engine->sink.display == target) {
                engine->displayHeld = true;
                engine->replayDeadline = 0;
                engine->pauseDisplay();
            }
        }
    } else {
        self->scheduleScan();
    }
    return kIOReturnSuccess;
}

void NVHDAEngine::pauseDisplay() {
    displayReady = false;
    const auto state = getState();
    if (state == kIOAudioEngineRunning || state == kIOAudioEngineResumed)
        pausedForDisplay = pauseAudioEngine() == kIOReturnSuccess;
}

void NVHDAEngine::resumeDisplay(bool ready) {
    if (displayReady)
        return;
    displayReady = ready;
    if (pausedForDisplay && getState() == kIOAudioEnginePaused)
        resumeAudioEngine();
    pausedForDisplay = false;
    if (auto *gate = getCommandGate()) {
        for (auto *start = starts; start; start = start->next)
            gate->commandWakeup(start);
    }
}

IOReturn NVHDAEngine::startClient(IOAudioEngineUserClient *client) {
    auto *gate = getCommandGate();
    if (!gate || isInactive() || device->isInactive() || !client)
        return kIOReturnNoDevice;
    for (auto *start = starts; start; start = start->next) {
        if (start->client == client)
            return kIOReturnBusy;
    }
    if (displayReady)
        return device->online ? IOAudioEngine::startClient(client) : kIOReturnOffline;

    // IOAudioFamily marks the client online before counting it. A stop during this wait cancels only this start.
    retain();
    setCommandGateUsage(this, true);
    PendingStart pending {client, starts, false};
    starts = &pending;
    AbsoluteTime deadline;
    clock_interval_to_deadline(kResumeSeconds, kSecondScale, &deadline);
    const auto wake = gate->commandSleep(&pending, deadline, THREAD_ABORTSAFE);
    auto **link = &starts;
    while (*link != &pending)
        link = &(*link)->next;
    *link = pending.next;
    setCommandGateUsage(this, false);
    IOReturn result = kIOReturnNoDevice;
    if (pending.cancelled)
        result = kIOReturnAborted;
    else if (wake == THREAD_TIMED_OUT)
        result = kIOReturnTimeout;
    else if (wake != THREAD_AWAKENED)
        result = kIOReturnAborted;
    else if (displayReady && !isInactive() && !client->isInactive() && device->online)
        result = IOAudioEngine::startClient(client);
    release();
    return result;
}

IOReturn NVHDAEngine::stopClient(IOAudioEngineUserClient *client) {
    for (auto *start = starts; start; start = start->next) {
        if (start->client == client) {
            start->cancelled = true;
            getCommandGate()->commandWakeup(start);
            return kIOReturnSuccess;
        }
    }
    return IOAudioEngine::stopClient(client);
}

bool NVHDADevice::initHardware(IOService *provider) {
    auto *controller = OSDynamicCast(IOPCIDevice, provider);
    if (!controller ||
        controller->getFunctionNumber() != 1 ||
        !IOAudioDevice::initHardware(provider) ||
        !controller->open(this))
        return false;
    pci = controller;
    memoryEnabled = pci->setMemoryEnable(true);
    bar = pci->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0, kIOMapInhibitCache);
    if (!bar || bar->getLength() < SD) {
        cleanup();
        return false;
    }

    const uint16_t caps = reg<uint16_t>(GCAP);
    firstStream = (caps >> 8) & 15;
    streamCount = (caps >> 12) & 15;
    addressBits = (caps & 1) ? 64 : 32;
    irq = IOInterruptEventSource::interruptEventSource(this, interrupt, pci);
    rescan = IOTimerEventSource::timerEventSource(this, scan);
    if (!streamCount ||
        caps == UINT16_MAX ||
        bar->getLength() < SD + (firstStream + streamCount) * Stride ||
        !irq ||
        !rescan ||
        getWorkLoop()->addEventSource(irq) != kIOReturnSuccess ||
        getWorkLoop()->addEventSource(rescan) != kIOReturnSuccess ||
        !dma.allocate(pci, addressBits, sizeof(Rings))) {
        NVRM_LOG("HDA controller resources unavailable (GCAP %04x)", caps);
        cleanup();
        return false;
    }
    rings = static_cast<Rings *>(dma.memory->getBytesNoCopy());
    setDeviceName("NVIDIA Display Audio");
    setDeviceShortName("NVIDIA Audio");
    setManufacturerName("NVIDIA");
    // Display audio shares one controller. Each engine publishes its sink's actual transport.
    setDeviceTransportType(kIOAudioDeviceTransportTypeDisplayPort);
    setDeviceCanBeDefault(kIOAudioDeviceCanBeDefaultOutput | kIOAudioDeviceCanBeSystemOutput);
    // initHardware runs outside the gate, so serialize the first verbs with unsolicited responses.
    const auto result = getWorkLoop()->runAction(
        [](OSObject *owner, void *, void *, void *, void *) -> IOReturn {
            auto *self = static_cast<NVHDADevice *>(owner);
            if (self->initialize())
                return kIOReturnSuccess;
            self->shutdown();
            return kIOReturnIOError;
        },
        this);
    if (result != kIOReturnSuccess) {
        NVRM_LOG("HDA initialization failed at PCI %02x:%02x.1", pci->getBusNumber(), pci->getDeviceNumber());
        cleanup();
        return false;
    }
    return true;
}

bool NVHDADevice::waitBit(unsigned offset, uint8_t bit, bool set) {
    for (unsigned i = 0; i < 1000; ++i) {
        if (bool(reg<uint8_t>(offset) & bit) == set)
            return true;
        IODelay(10);
    }
    NVRM_LOG("HDA register %x timed out waiting for bit %x=%u", offset, bit, set);
    return false;
}

bool NVHDADevice::initialize() {
    pci->setMemoryEnable(true);
    reg<uint32_t>(INTCTL) = 0;
    reg<uint16_t>(STATESTS) = 0x7fff;
    reg<uint32_t>(GCTL) = 0;
    if (!waitBit(GCTL, kControllerReset, false))
        return false;
    IODelay(100);
    reg<uint32_t>(GCTL) = kControllerReset;
    if (!waitBit(GCTL, kControllerReset, true))
        return false;
    IOSleep(1);
    const uint16_t present = reg<uint16_t>(STATESTS) & 0x7fff;
    reg<uint16_t>(STATESTS) = present;
    if (!present || (present & (present - 1)))
        return false;
    codec = uint8_t(__builtin_ctz(present));

    // Enable PCI snooping for the command rings and both stream directions.
    constexpr UInt8 transfer = 0x4e, input = 0x4d, output = 0x4c;
    pci->configWrite8(transfer, pci->configRead8(transfer) | 0x0f);
    pci->configWrite8(input, pci->configRead8(input) | 1);
    pci->configWrite8(output, pci->configRead8(output) | 1);
    pci->setBusMasterEnable(true);
    wp = rp = 0;
    const uint64_t rirb = dma.address + offsetof(Rings, responses);
    reg<uint32_t>(CORBLBASE) = uint32_t(dma.address);
    reg<uint32_t>(CORBUBASE) = uint32_t(dma.address >> 32);
    reg<uint32_t>(RIRBLBASE) = uint32_t(rirb);
    reg<uint32_t>(RIRBUBASE) = uint32_t(rirb >> 32);
    reg<uint8_t>(CORBSIZE) = kRing256;
    reg<uint8_t>(RIRBSIZE) = kRing256;
    if ((reg<uint8_t>(CORBSIZE) & 3) != kRing256 || (reg<uint8_t>(RIRBSIZE) & 3) != kRing256)
        return false;
    reg<uint16_t>(CORBWP) = 0;
    reg<uint16_t>(CORBRP) = kPointerReset;
    reg<uint16_t>(RIRBWP) = kPointerReset;
    reg<uint16_t>(RINTCNT) = 1;
    reg<uint8_t>(RIRBSTS) = kResponseIRQ | kOverrun;
    reg<uint8_t>(RIRBCTL) = kRingDMA | kResponseIRQ;
    reg<uint8_t>(CORBCTL) = kRingDMA;
    reg<uint32_t>(GCTL) = kControllerReset | kUnsolicited;
    online = true;
    if (!discover())
        return false;

    for (unsigned i = 0; i < audioEngines->getCount(); ++i) {
        auto *engine = static_cast<NVHDAEngine *>(audioEngines->getObject(i));
        if (verb(engine->converter, Parameter, Widget) & kPowerControl)
            verb(engine->converter, Power, 0);
        verb(engine->pin, Select, engine->mux);
    }
    if (!online)
        return false;
    irq->enable();
    reg<uint32_t>(INTCTL) = kGlobalIRQ | kControllerIRQ;
    scheduleScan();
    return true;
}

void NVHDADevice::shutdown() {
    rescan->cancelTimeout();
    scanDeadline = 0;
    const bool alreadyStopped =
        recovery == Recovery::Pending || recovery == Recovery::Wake || recovery == Recovery::Retire;
    recovery = Recovery::Idle;
    if (alreadyStopped)
        return;
    online = false;
    irq->disable();
    reg<uint32_t>(INTCTL) = 0;
    for (unsigned i = firstStream; i < firstStream + streamCount; ++i)
        reg<uint8_t>(SD + i * Stride + CTL) = 0;
    reg<uint8_t>(CORBCTL) = 0;
    reg<uint8_t>(RIRBCTL) = 0;
    reg<uint32_t>(GCTL) = 0;
    waitBit(GCTL, kControllerReset, false);
    pci->setBusMasterEnable(false);
}

void NVHDADevice::controllerTimedOut() {
    const bool retry = recovery == Recovery::Idle;
    shutdown();
    if (isInactive())
        return;
    if (!retry)
        NVRM_LOG("HDA recovery timed out, controller offline");
    // Unwind the current verb and engine callback before retiring routes and resetting the controller.
    recovery = retry ? Recovery::Pending : Recovery::Retire;
    rescan->setTimeoutMS(retry ? kSettleMS : 0);
}

void NVHDADevice::cleanup() {
    if (irq && irq->getWorkLoop())
        getWorkLoop()->removeEventSource(irq);
    if (rescan && rescan->getWorkLoop())
        getWorkLoop()->removeEventSource(rescan);
    OSSafeReleaseNULL(irq);
    OSSafeReleaseNULL(rescan);
    dma.release();
    OSSafeReleaseNULL(bar);
    pci->setMemoryEnable(memoryEnabled);
    pci->close(this);
    pci = nullptr;
}

void NVHDADevice::shutdownController() {
    getWorkLoop()->runAction(
        [](OSObject *owner, void *, void *, void *, void *) -> IOReturn {
            auto *self = static_cast<NVHDADevice *>(owner);
            if (self->shuttingDown)
                return kIOReturnSuccess;
            self->shuttingDown = true;
            if (self->online || self->recovery != Recovery::Idle)
                self->shutdown();
            for (unsigned i = 0; self->audioEngines && i < self->audioEngines->getCount(); ++i)
                static_cast<NVHDAEngine *>(self->audioEngines->getObject(i))->resumeDisplay(false);
            return kIOReturnSuccess;
        },
        this);
}

void NVHDADevice::systemWillShutdown(IOOptionBits specifier) {
    if (specifier == kIOMessageSystemWillRestart || specifier == kIOMessageSystemWillPowerOff)
        shutdownController();
    IOAudioDevice::systemWillShutdown(specifier);
}

void NVHDADevice::stop(IOService *provider) {
    shutdownController();
    IOAudioDevice::stop(provider);
    cleanup();
}

IOReturn NVHDADevice::performPowerStateChange(IOAudioDevicePowerState oldState,
                                              IOAudioDevicePowerState newState,
                                              UInt32 *delay) {
    *delay = 0;
    if (shuttingDown)
        return kIOReturnSuccess;
    if (newState == kIOAudioDeviceSleep) {
        for (unsigned i = 0; i < audioEngines->getCount(); ++i)
            static_cast<NVHDAEngine *>(audioEngines->getObject(i))->displayReady = false;
        if (online || recovery != Recovery::Idle)
            shutdown();
    } else if (oldState == kIOAudioDeviceSleep && !online && !isInactive() && !initialize()) {
        // Complete IOAudioDevice's wake. Keep clients gated until the one deferred retry and ELD scan.
        shutdown();
        recovery = Recovery::Wake;
        rescan->setTimeoutMS(kSettleMS);
        NVRM_LOG("HDA resume failed, retrying once");
    }
    return kIOReturnSuccess;
}

bool NVHDADevice::response(uint32_t &value) {
    const uint8_t end = uint8_t(reg<uint16_t>(RIRBWP));
    while (rp != end) {
        const auto &entry = rings->responses[++rp];
        if ((entry.flags & 15) != codec)
            continue;
        if (entry.flags & (1 << 4)) {
            scheduleScan();
            continue;
        }
        value = entry.value;
        return true;
    }
    return false;
}

// The device gate serializes solicited verbs with the interrupt handler that drains the same ring.
uint32_t NVHDADevice::verb(unsigned nid, Verb opcode, unsigned payload) {
    if (!online)
        return 0;
    rings->commands[++wp] = (uint32_t(codec) << 28) | (nid << 20) | (opcode << 8) | payload;
    OSSynchronizeIO();
    reg<uint16_t>(CORBWP) = wp;
    for (unsigned i = 0; i < 500; ++i) {
        uint32_t value;
        if (response(value))
            return value;
        IODelay(10);
    }
    NVRM_LOG("HDA command %x timed out on node %u", opcode, nid);
    controllerTimedOut();
    return 0;
}

bool NVHDADevice::discover() {
    if ((verb(0, Parameter, Vendor) >> 16) != 0x10de)
        return false;
    const uint32_t groups = verb(0, Parameter, Nodes);
    group = 0;
    for (unsigned i = 0; i < (groups & 0xff); ++i) {
        const unsigned nid = ((groups >> 16) & 0xff) + i;
        if (nid && nid < 128 && (verb(nid, Parameter, GroupType) & 0xff) == 1) {
            group = uint8_t(nid);
            break;
        }
    }
    if (!group)
        return false;
    verb(group, Power, 0);
    const uint32_t nodes = verb(group, Parameter, Nodes);
    const unsigned first = (nodes >> 16) & 0xff;
    const unsigned end = first + (nodes & 0xff);
    if (!first || end > 128)
        return false;
    pinCount = 0;
    for (unsigned nid = first; online && nid < end; ++nid) {
        const uint32_t caps = verb(nid, Parameter, Widget);
        constexpr uint32_t pinType = 4, connections = 1 << 8, unsolicited = 1 << 7;
        constexpr uint32_t required = kDigital | connections | unsolicited;
        if (((caps >> 20) & 15) != pinType || (caps & required) != required)
            continue;
        const uint32_t pinCaps = verb(nid, Parameter, PinCaps);
        constexpr uint32_t output = 1 << 4, hdmi = 1 << 7, dp = 1 << 24;
        if (!(pinCaps & output) || !(pinCaps & (hdmi | dp)))
            continue;
        if (pinCount == sizeof(pins) / sizeof(pins[0]))
            return false;
        if (caps & kPowerControl)
            verb(nid, Power, 0);
        verb(nid, DeviceSelect, 0);
        verb(nid, PinControl, 0);
        verb(nid, Unsolicited, 0x80 | (pinCount + 1));
        auto &pin = pins[pinCount++];
        pin.nid = uint8_t(nid);
        pin.eldDeadline = 0;
        pin.dmaBlocked = false;
    }
    NVRM_DBG("HDA codec %u, %u pins, %u output streams", codec, pinCount, streamCount);
    return online && pinCount;
}

bool NVHDADevice::readSink(uint8_t pin, NVHDASink &sink, bool &pending) {
    const uint32_t sense = verb(pin, Sense);
    NVRM_DBG("HDA pin %u sense %08x", pin, sense);
    if (!(sense & kPresent))
        return false;
    if ((sense & kSinkReady) != kSinkReady) {
        pending = true;
        return false;
    }
    const unsigned capacity = verb(pin, DIPSize, 1 << 3) & 0xff;
    if (capacity < 20)
        return false;
    uint8_t eld[NVHDASink::kMaxELD];
    unsigned size = 4;
    for (unsigned i = 0; i < size; ++i) {
        const uint32_t byte = verb(pin, ELD, i);
        if (!(byte & (1U << 31))) {
            pending = true;
            return false;
        }
        eld[i] = uint8_t(byte);
        if (i == 2) {
            size = 4 + 4 * eld[2];
            if (size > sizeof(eld) || size > capacity)
                return false;
        }
    }
    const auto after = verb(pin, Sense) & kSinkReady;
    pending = after == kPresent;
    return after == kSinkReady && sink.parse(eld, size);
}

bool NVHDADevice::route(NVHDAEngine *engine) {
    uint32_t used = 0;
    for (unsigned i = 0; i < audioEngines->getCount(); ++i)
        used |= 1U << static_cast<NVHDAEngine *>(audioEngines->getObject(i))->streamIndex;
    unsigned slot = firstStream;
    while (slot < firstStream + streamCount && (used & (1U << slot)))
        ++slot;
    if (slot == firstStream + streamCount)
        return false;

    const uint32_t pinCaps = verb(engine->pin, Parameter, Widget);
    const unsigned list = verb(engine->pin, Parameter, Connections);
    const unsigned width = (list & 0x80) ? 16 : 8;
    const unsigned mask = (1U << width) - 1;
    uint32_t entries = 0;
    for (unsigned i = 0; i < (list & 0x7f); ++i) {
        if (i % (32 / width) == 0)
            entries = verb(engine->pin, Connection, i);
        const unsigned nid = entries & mask;
        entries >>= width;
        if (!nid || nid >= 128)
            return false;
        bool busy = false;
        for (unsigned j = 0; j < audioEngines->getCount(); ++j)
            busy |= static_cast<NVHDAEngine *>(audioEngines->getObject(j))->converter == nid;
        if (busy)
            continue;
        const uint32_t caps = verb(nid, Parameter, Widget);
        constexpr unsigned overrideFormats = 1 << 4;
        if (((caps >> 20) & 15) || !(caps & kDigital))
            continue;
        const unsigned source = (caps & overrideFormats) ? nid : group;
        if (!(verb(source, Parameter, Formats) & 1) ||
            !engine->formats.configure(engine->sink, verb(source, Parameter, PCM), pinCaps, caps))
            continue;
        if (caps & kPowerControl)
            verb(nid, Power, 0);
        verb(engine->pin, Select, i);
        engine->converter = uint8_t(nid);
        engine->mux = uint8_t(i);
        engine->streamIndex = uint8_t(slot);
        engine->base = SD + slot * Stride;
        engine->tag = uint8_t(slot - firstStream + 1);
        return online;
    }
    return false;
}

void NVHDADevice::scheduleScan(AbsoluteTime deadline) {
    if (!online)
        return;
    if (!deadline)
        clock_interval_to_deadline(kSettleMS, kMillisecondScale, &deadline);
    if (!scanDeadline || deadline < scanDeadline) {
        scanDeadline = deadline;
        rescan->wakeAtTime(deadline);
    }
}

void NVHDADevice::scan(OSObject *owner, IOTimerEventSource *) {
    auto *self = static_cast<NVHDADevice *>(owner);
    self->scanDeadline = 0;
    self->updateOutputs();
}

void NVHDADevice::retireOutputs() {
    for (unsigned i = 0; i < audioEngines->getCount(); ++i)
        static_cast<NVHDAEngine *>(audioEngines->getObject(i))->resumeDisplay(false);
    deactivateAllAudioEngines();
}

void NVHDADevice::updateOutputs() {
    if (isInactive())
        return;
    if (!online) {
        if (recovery == Recovery::Idle)
            return;
        const bool wake = recovery == Recovery::Wake;
        if (!wake)
            retireOutputs();
        if (recovery == Recovery::Retire) {
            recovery = Recovery::Idle;
            return;
        }
        recovery = Recovery::AwaitingDMA;
        if (!initialize()) {
            shutdown();
            if (wake)
                retireOutputs();
            NVRM_LOG("HDA controller recovery failed");
        }
        return;
    }
    AbsoluteTime now;
    clock_get_uptime(&now);
    for (unsigned i = 0; online && i < pinCount; ++i) {
        auto &pin = pins[i];
        NVHDASink sink {};
        bool pending = false;
        pin.needsEngine = readSink(pin.nid, sink, pending);
        if (pending) {
            // ELDV changes raise unsolicited responses. Allow one early reread, then wait for the event or expiry.
            if (!pin.eldDeadline) {
                clock_interval_to_deadline(kResumeSeconds, kSecondScale, &pin.eldDeadline);
                scheduleScan();
            } else if (now < pin.eldDeadline) {
                scheduleScan(pin.eldDeadline);
            }
        } else {
            pin.eldDeadline = 0;
            if (pin.dmaBlocked && (!pin.needsEngine || !pin.sink.sameOutput(sink)))
                pin.dmaBlocked = false;
            pin.sink = sink;
        }
    }

    // Release vanished routes first so a moved cable can reuse the same stream.
    for (unsigned i = audioEngines->getCount(); i > 0; --i) {
        auto *engine = static_cast<NVHDAEngine *>(audioEngines->getObject(i - 1));
        bool keep = false;
        for (unsigned j = 0; online && j < pinCount; ++j) {
            auto &pin = pins[j];
            if (pin.nid != engine->pin)
                continue;
            const auto power = NVRMOpenRegistry::queryDisplayAudioPower(pci, engine->sink.display);
            bool displayWait = false;
            if (power == NVRMDisplayAudioPower::Off) {
                engine->displayHeld = true;
                engine->replayDeadline = 0;
                displayWait = true;
            } else if (power == NVRMDisplayAudioPower::Restoring) {
                if (!engine->replayDeadline) {
                    engine->displayHeld = true;
                    clock_interval_to_deadline(kResumeSeconds, kSecondScale, &engine->replayDeadline);
                }
                if (now < engine->replayDeadline) {
                    scheduleScan(engine->replayDeadline);
                    displayWait = true;
                } else if (engine->displayHeld) {
                    engine->displayHeld = false;
                    NVRM_LOG("HDA pin %u display replay timed out", pin.nid);
                }
            } else {
                engine->replayDeadline = 0;
                if (engine->displayHeld) {
                    engine->displayHeld = false;
                    // A blanked link may have spent its entire ELD wait before wake completed.
                    if (pin.eldDeadline) {
                        clock_interval_to_deadline(kResumeSeconds, kSecondScale, &pin.eldDeadline);
                        scheduleScan();
                    }
                }
            }
            const bool same = pin.needsEngine && pin.sink.sameOutput(engine->sink);
            if (engine->streamRecovery == NVHDAEngine::StreamRecovery::Retire) {
                pin.dmaBlocked = same || pin.eldDeadline;
                break;
            }
            const bool held = displayWait || now < pin.eldDeadline;
            keep = held || same;
            if (keep)
                pin.needsEngine = false;
            if (held)
                engine->displayReady = false;
            else if (same)
                engine->resumeDisplay(true);
            else if (pin.eldDeadline)
                NVRM_LOG("HDA pin %u ELD timed out", pin.nid);
            break;
        }
        if (!keep) {
            engine->resumeDisplay(false);
            engine->stopAudioEngine();
            engine->terminate(kIOServiceRequired);
            audioEngines->removeObject(i - 1);
        }
    }
    for (unsigned i = 0; online && i < pinCount; ++i) {
        const auto &pin = pins[i];
        if (!pin.needsEngine || pin.dmaBlocked)
            continue;
        auto *engine = new NVHDAEngine;
        if (!engine)
            return;
        engine->pin = pin.nid;
        engine->sink = pin.sink;
        if (!engine->init(nullptr) ||
            engine->useHiResSampleInterval() != kIOReturnSuccess ||
            !route(engine) ||
            activateAudioEngine(engine) != kIOReturnSuccess)
            NVRM_LOG("HDA could not activate output on pin %u", pin.nid);
        else
            NVRM_DBG("HDA pin %u, display %x, converter %u, stream %u",
                     pin.nid,
                     pin.sink.display,
                     engine->converter,
                     engine->tag);
        engine->release();
    }
}

void NVHDADevice::interrupt(OSObject *owner, IOInterruptEventSource *, int) {
    auto *self = static_cast<NVHDADevice *>(owner);
    if (!self->online)
        return;
    const uint32_t pending = self->reg<uint32_t>(INTSTS);
    if (pending == UINT32_MAX || !(pending & kGlobalIRQ))
        return;
    for (unsigned i = 0; self->online && i < self->audioEngines->getCount(); ++i) {
        auto *engine = static_cast<NVHDAEngine *>(self->audioEngines->getObject(i));
        if (!(pending & (1U << engine->streamIndex)))
            continue;
        const uint8_t status = self->reg<uint8_t>(engine->base + STS);
        self->reg<uint8_t>(engine->base + STS) = status & (kComplete | kErrors);
        using StreamRecovery = NVHDAEngine::StreamRecovery;
        if (engine->running && (status & kErrors)) {
            const bool retry = engine->streamRecovery == StreamRecovery::Idle;
            NVRM_LOG("HDA stream %u DMA error %x, %s", engine->tag, status, retry ? "retrying" : "retiring output");
            // Pause detaches active clients before the ELD scan resumes or retires this output.
            engine->pauseDisplay();
            engine->streamRecovery = retry ? StreamRecovery::AwaitingDMA : StreamRecovery::Retire;
            self->scheduleScan();
        } else if (engine->running && (status & kComplete)) {
            engine->takeTimeStamp();
            engine->streamRecovery = StreamRecovery::Idle;
            // Reopening a published stream can repeat the fault. Only a full DMA wrap rearms recovery.
            if (self->recovery == Recovery::AwaitingDMA)
                self->recovery = Recovery::Idle;
#ifdef DEBUG
            if (engine->getStatus()->fCurrentLoopCount == 1)
                NVRM_DBG("HDA pin %u first DMA wrap, frame %u", engine->pin, engine->getCurrentSampleFrame());
#endif
        }
    }
    if (self->online && (pending & kControllerIRQ)) {
        const uint8_t status = self->reg<uint8_t>(RIRBSTS);
        self->reg<uint8_t>(RIRBSTS) = status & (kResponseIRQ | kOverrun);
        uint32_t unused;
        self->response(unused);
        if (status & kOverrun)
            self->scheduleScan();
    }
}

bool NVHDAEngine::initHardware(IOService *provider) {
    device = OSDynamicCast(NVHDADevice, provider);
    if (!device ||
        !IOAudioEngine::initHardware(provider) ||
        !dma.allocate(device->pci, device->addressBits, kFrames * formats.maxFrameBytes + 2 * sizeof(Descriptor)))
        return false;
    const UInt32 transport = sink.dp ? kIOAudioDeviceTransportTypeDisplayPort : kIOAudioDeviceTransportTypeHdmi;
    if (!setProperty(kIOAudioDeviceTransportTypeKey, transport, 32))
        return false;
    setDescription(sink.name[0] ? sink.name : (sink.dp ? "DisplayPort" : "HDMI"));
    const IOAudioSampleRate initialRate {NVHDAPCM::kRates[formats.entries[formats.preferred].rate], 0};
    setSampleRate(&initialRate);
    setNumSampleFramesPerBuffer(kFrames);
    auto *stream = new IOAudioStream;
    if (!stream)
        return false;
    bool ok = stream->initWithAudioEngine(this, kIOAudioStreamDirectionOutput, 1);
    if (ok) {
        IOAudioStreamFormat initial {};
        IOAudioStreamFormatExtension initialExtension {};
        for (unsigned i = 0; i < formats.count; ++i) {
            const auto &pcm = formats.entries[i];
            const IOAudioSampleRate rate {NVHDAPCM::kRates[pcm.rate], 0};
            const IOAudioStreamFormat format {
                pcm.channels,
                kIOAudioStreamSampleFormatLinearPCM,
                kIOAudioStreamNumericRepresentationSignedInt,
                NVHDAPCM::kDepths[pcm.depth],
                pcm.width(),
                uint8_t(pcm.depth ? kIOAudioStreamAlignmentHighByte : kIOAudioStreamAlignmentLowByte),
                kIOAudioStreamByteOrderLittleEndian,
                true,
                i};
            const IOAudioStreamFormatExtension extension {
                kFormatExtensionCurrentVersion, 0, 1, pcm.channels * (pcm.width() / 8U)};
            stream->addAvailableFormat(&format, &extension, &rate, &rate);
            if (i == formats.preferred) {
                initial = format;
                initialExtension = extension;
            }
        }
        ok = stream->setFormat(&initial, &initialExtension) == kIOReturnSuccess &&
             addAudioStream(stream) == kIOReturnSuccess;
    }
    stream->release();
    return ok;
}

IOReturn NVHDAEngine::performFormatChange(IOAudioStream *stream,
                                          const IOAudioStreamFormat *format,
                                          const IOAudioStreamFormatExtension *extension,
                                          const IOAudioSampleRate *rate) {
    if (isInactive() || !device->online)
        return kIOReturnOffline;
    if (running)
        return kIOReturnBusy;
    if (!stream || !format || format->fDriverTag >= formats.count)
        return kIOReturnBadArgument;
    // IOAudioStream resolves the driver tag against its discrete format and rate list.
    const auto &pcm = formats.entries[format->fDriverTag];
    if (!rate)
        rate = getSampleRate();
    if (!rate ||
        rate->fraction ||
        rate->whole != NVHDAPCM::kRates[pcm.rate] ||
        format->fNumChannels != pcm.channels ||
        format->fBitDepth != NVHDAPCM::kDepths[pcm.depth] ||
        format->fBitWidth != pcm.width() ||
        (extension && (extension->fFlags ||
                       extension->fFramesPerPacket != 1 ||
                       extension->fBytesPerPacket != pcm.channels * (pcm.width() / 8))))
        return kIOReturnBadArgument;

    const auto layout = NVHDALayout::select(sink.speakers, pcm.channels);
    auto *labels = OSArray::withCapacity(pcm.channels);
    if (!labels)
        return kIOReturnNoMemory;
    uint8_t mapping[NVHDAPCM::kMaxChannels];
    for (unsigned i = 0; i < sizeof(mapping); ++i)
        mapping[i] = uint8_t(0xf0 | i);
    auto add = [&](unsigned slot, uint32_t label) {
        auto *number = OSNumber::withNumber(label, 32);
        if (number) {
            mapping[slot] = uint8_t((labels->getCount() << 4) | slot);
            labels->setObject(number);
            number->release();
        }
    };
    add(0, kIOAudioChannelLabel_Left);
    add(1, kIOAudioChannelLabel_Right);
    if (layout.speakers & NVHDALayout::Center)
        add(3, kIOAudioChannelLabel_Center);
    if (layout.speakers & NVHDALayout::LFE)
        add(2, kIOAudioChannelLabel_LFEScreen);
    if (layout.speakers & NVHDALayout::Surround) {
        add(4, kIOAudioChannelLabel_LeftSurround);
        add(5, kIOAudioChannelLabel_RightSurround);
    }
    if (layout.speakers & NVHDALayout::RearCenter)
        add((layout.speakers & NVHDALayout::Surround) ? 6 : 4, kIOAudioChannelLabel_CenterSurround);
    if (layout.speakers & NVHDALayout::RearPair) {
        add(6, kIOAudioChannelLabel_RearSurroundLeft);
        add(7, kIOAudioChannelLabel_RearSurroundRight);
    }
    if (layout.speakers & NVHDALayout::FrontCenterPair) {
        add(6, kIOAudioChannelLabel_LeftCenter);
        add(7, kIOAudioChannelLabel_RightCenter);
    }

    const unsigned bytes = kFrames * pcm.frameBytes();
    const auto previous = device->reg<uint16_t>(base + FMT);
    device->reg<uint16_t>(base + FMT) = pcm.format();
    const unsigned fifo = device->reg<uint16_t>(base + FIFOS);
    const bool ok =
        fifo < bytes && labels->getCount() == pcm.channels && setProperty(kIOAudioEngineOutputChannelLayoutKey, labels);
    labels->release();
    if (!ok) {
        device->reg<uint16_t>(base + FMT) = previous;
        return fifo >= bytes ? kIOReturnIOError : kIOReturnNoMemory;
    }
    active = pcm;
    allocation = layout.allocation;
    memcpy(slots, mapping, sizeof(slots));
    // Keep the aligned BDL beyond the largest format even when the current ring is shorter.
    auto *samples = static_cast<uint8_t *>(dma.memory->getBytesNoCopy());
    auto *bdl = reinterpret_cast<Descriptor *>(samples + kFrames * formats.maxFrameBytes);
    bdl[0] = Descriptor {dma.address, bytes / 2, 0};
    bdl[1] = Descriptor {dma.address + bytes / 2, bytes / 2, 1};
    stream->setSampleBuffer(samples, bytes);
    // LPIB tracks the link. DMA may already have fetched the next FIFO of samples.
    setOutputSampleOffset((fifo + pcm.frameBytes() - 1) / pcm.frameBytes());
    NVRM_DBG("HDA pin %u, %u channels, %u-bit, %u Hz, allocation %x",
             pin,
             pcm.channels,
             format->fBitDepth,
             rate->whole,
             allocation);
    return kIOReturnSuccess;
}

OSString *NVHDAEngine::getGlobalUniqueID() {
    char uid[64];
    snprintf(
        uid, sizeof(uid), "NVHDA:%02x:%02x.1:%u", device->pci->getBusNumber(), device->pci->getDeviceNumber(), pin);
    return OSString::withCString(uid);
}

void NVHDAEngine::free() {
    dma.release();
    IOAudioEngine::free();
}

IOReturn NVHDAEngine::performAudioEngineStart() {
    if (isInactive() || !device->online || !displayReady)
        return kIOReturnOffline;
    NVHDASink current {};
    bool pending = false;
    if (!device->readSink(pin, current, pending) || !sink.sameOutput(current)) {
        device->scheduleScan();
        return kIOReturnOffline;
    }
    auto &hda = *device;
    hda.reg<uint8_t>(base + CTL) = kStreamReset;
    if (!hda.waitBit(base + CTL, kStreamReset, true))
        return kIOReturnIOError;
    hda.reg<uint8_t>(base + CTL) = 0;
    if (!hda.waitBit(base + CTL, kStreamReset, false))
        return kIOReturnIOError;
    const uint64_t bdl = dma.address + kFrames * formats.maxFrameBytes;
    hda.reg<uint8_t>(base + STS) = kComplete | kErrors;
    const auto streamTag = uint8_t(tag << 4);
    hda.reg<uint8_t>(base + TAG) = streamTag;
    hda.reg<uint32_t>(base + CBL) = kFrames * active.frameBytes();
    hda.reg<uint16_t>(base + FMT) = active.format();
    hda.reg<uint16_t>(base + LVI) = 1;
    hda.reg<uint32_t>(base + BDPL) = uint32_t(bdl);
    hda.reg<uint32_t>(base + BDPU) = uint32_t(bdl >> 32);

    hda.verb(pin, Select, mux);
    hda.verb(converter, Channels, active.channels - 1);
    hda.verb(converter, SetFormat, active.format());
    hda.verb(converter, Stream, streamTag);
    hda.verb(converter, Digital, 1);
    for (auto slot : slots)
        hda.verb(pin, ChannelSlot, slot);
    uint8_t packet[NVHDASink::kInfoFrameSize];
    sink.infoFrame(packet, active.channels, allocation);
    hda.verb(pin, DIPIndex, 0);
    hda.verb(pin, DIPTransmit, 0);
    for (auto byte : packet)
        hda.verb(pin, DIPData, byte);
    hda.verb(pin, DIPIndex, 0);
    hda.verb(pin, DIPTransmit, 3 << 6);
    hda.verb(pin, PinControl, 1 << 6);
    if (!hda.online)
        return kIOReturnIOError;

    hda.reg<uint32_t>(INTCTL) |= 1U << streamIndex;
    takeTimeStamp(false);
    hda.reg<uint8_t>(base + CTL) = kRun | kComplete | kErrors;
    if (!hda.waitBit(base + CTL, kRun, true)) {
        performAudioEngineStop();
        return kIOReturnIOError;
    }
    running = true;
    return kIOReturnSuccess;
}

void NVHDAEngine::performFlush() {
    // The erase timer runs on a separate work loop. A gated stop can remove that timer,
    // so defer a contended flush to the next tick instead of waiting for the device gate.
    getCommandGate()->attemptAction([](OSObject *owner, void *, void *, void *, void *) -> IOReturn {
        static_cast<NVHDAEngine *>(owner)->IOAudioEngine::performFlush();
        return kIOReturnSuccess;
    });
}

IOReturn NVHDAEngine::performAudioEngineStop() {
    running = false;
    auto &hda = *device;
    if (hda.online) {
        hda.reg<uint32_t>(INTCTL) &= ~(1U << streamIndex);
        hda.reg<uint8_t>(base + CTL) = 0;
        if (!hda.waitBit(base + CTL, kRun, false)) {
            hda.controllerTimedOut();
            return kIOReturnSuccess;
        }
        hda.reg<uint8_t>(base + STS) = kComplete | kErrors;
        hda.verb(pin, PinControl, 0);
        hda.verb(pin, DIPIndex, 0);
        hda.verb(pin, DIPTransmit, 0);
        hda.verb(converter, Digital, 0);
        hda.verb(converter, Stream, 0);
    }
    return kIOReturnSuccess;
}

UInt32 NVHDAEngine::getCurrentSampleFrame() {
    if (!running || !device->online)
        return 0;
    return (device->reg<uint32_t>(base + LPIB) / active.frameBytes()) % kFrames;
}

// HDA transmits channel pairs. Expand odd layouts backwards so the input stays intact.
template <typename T> static void packSamples(T *samples, unsigned frames, const NVHDAPCM &pcm) {
    const unsigned stride = pcm.streamChannels();
    const auto mask = T(~0U << (pcm.width() - NVHDAPCM::kDepths[pcm.depth]));
    if (stride == pcm.channels && !pcm.depth)
        return;
    while (frames) {
        --frames;
        auto *dst = samples + frames * stride;
        const auto *src = samples + frames * pcm.channels;
        if (stride != pcm.channels)
            dst[pcm.channels] = 0;
        for (unsigned i = pcm.channels; i; --i)
            dst[i - 1] = src[i - 1] & mask;
    }
}

IOReturn NVHDAEngine::clipOutputSamples(
    const void *mix, void *samples, UInt32 first, UInt32 frames, const IOAudioStreamFormat *, IOAudioStream *) {
    if (!mix || !samples || first >= kFrames || frames > kFrames - first)
        return kIOReturnBadArgument;
    const auto *src = static_cast<const Float32 *>(mix) + active.channels * first;
    auto *dst = static_cast<uint8_t *>(samples) + active.frameBytes() * first;
    const unsigned count = active.channels * frames;
    if (active.depth) {
        auto *out = reinterpret_cast<SInt32 *>(dst);
        IOAF_Float32ToNativeInt32(src, out, count);
        packSamples(out, frames, active);
    } else {
        auto *out = reinterpret_cast<SInt16 *>(dst);
        IOAF_Float32ToNativeInt16(src, out, count);
        packSamples(out, frames, active);
    }
    return kIOReturnSuccess;
}

IOReturn NVHDAEngine::eraseOutputSamples(const void *mix,
                                         void *samples,
                                         UInt32 first,
                                         UInt32 frames,
                                         const IOAudioStreamFormat *format,
                                         IOAudioStream *stream) {
    if (first >= kFrames || frames > kFrames - first)
        return kIOReturnBadArgument;
    if (samples)
        bzero(static_cast<uint8_t *>(samples) + first * active.frameBytes(), frames * active.frameBytes());
    return IOAudioEngine::eraseOutputSamples(mix, nullptr, first, frames, format, stream);
}
