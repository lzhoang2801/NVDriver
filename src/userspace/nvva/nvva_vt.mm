//
// nvva_vt.mm
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_avd.hpp"
#include <dlfcn.h>

namespace {

struct SystemAMD {
    void *bundle = dlopen("/System/Library/Extensions/AMDRadeonVADriver2.bundle/Contents/MacOS/AMDRadeonVADriver2",
                          RTLD_LAZY | RTLD_LOCAL | RTLD_FIRST);
    decltype(&AVD_CreateAVDAccelerator) create =
        bundle ? reinterpret_cast<decltype(create)>(dlsym(bundle, "AVD_CreateAVDAccelerator")) : nullptr;
    decltype(&AVD_DestroyAVDAccelerator) destroy =
        bundle ? reinterpret_cast<decltype(destroy)>(dlsym(bundle, "AVD_DestroyAVDAccelerator")) : nullptr;

    ~SystemAMD() {
        if (bundle)
            dlclose(bundle);
    }
};

const SystemAMD &systemAMD() {
    static const SystemAMD amd;
    return amd;
}

bool usesSystemAMD(io_service_t service) {
    CFTypeRef name = IORegistryEntryCreateCFProperty(service, CFSTR("IODVDBundleName"), nullptr, 0);
    if (!name)
        return false;
    const bool match = CFEqual(name, CFSTR("AMDRadeonVADriver2"));
    CFRelease(name);
    return match;
}

}

int AVD_CreateAVDAccelerator(nvva::avd::Table **out, const nvva::avd::Input *input, nvva::avd::Reply *reply) {
    using namespace nvva::avd;
    if (!out)
        return Invalid;
    *out = nullptr;
    if (reply && input && input->services && input->services[0] && usesSystemAMD(input->services[0])) {
        const auto &amd = systemAMD();
        return amd.create && amd.destroy ? amd.create(out, input, reply) : Failed;
    }
    if (!reply ||
        !input ||
        input->index ||
        !input->services ||
        !(input->mask & 1U) ||
        input->reserved[0] ||
        input->reserved[1])
        return Invalid;
    const auto service = input->services[0];
    const uint32_t mask = NVVADevice::decodeMask(service);
    uint32_t encodeClass = 0;
    const uint32_t encodeMask = NVVADevice::encodeMask(service, &encodeClass);
    if (!mask && !encodeMask)
        return Invalid;
    std::unique_ptr<Accelerator> accelerator(new (std::nothrow) Accelerator(mask, encodeMask, encodeClass));
    if (!accelerator)
        return NoMemory;
    if (IOObjectRetain(service) != KERN_SUCCESS)
        return Failed;
    accelerator->service = service;
    accelerator->table = Table {accelerator.get(),
                                Driver::create,
                                Driver::destroy,
                                Driver::createContexts,
                                Driver::deleteContexts,
                                Driver::streamInfo,
                                Driver::allocateStream,
                                Driver::freeStream,
                                Driver::pixelInfo,
                                Driver::allocatePixels,
                                Driver::freePixels,
                                Driver::schedule,
                                Driver::query,
                                Driver::setContext,
                                Driver::unsupported,
                                Driver::setDriver,
                                Driver::getDriver};
    *reply = Reply {renderer, 0, &accelerator->catalog.caps, {1, 0, 0}, "NVVADriver", {}};
    *out = &accelerator.release()->table;
    return Success;
}

int AVD_DestroyAVDAccelerator(nvva::avd::Table *table) {
    using namespace nvva::avd;
    if (!table || !table->create)
        return Invalid;
    if (table->create != Driver::create) {
        const auto &amd = systemAMD();
        Dl_info creator {}, driver {};
        if (amd.destroy && dladdr(reinterpret_cast<void *>(amd.create), &creator) &&
            dladdr(reinterpret_cast<void *>(table->create), &driver) && creator.dli_fbase == driver.dli_fbase)
            return amd.destroy(table);
        return Invalid;
    }
    if (!table->owner)
        return Invalid;
    auto *accelerator = static_cast<Accelerator *>(table->owner);
    if (&accelerator->table != table)
        return Invalid;
    delete accelerator;
    return Success;
}
