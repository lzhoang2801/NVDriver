//
// nvva_vt.cpp
// NVVADriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvva_avd.hpp"
#include <dlfcn.h>

namespace nvva::avd {

class SystemAMD {
    using Create = decltype(&AVD_CreateAVDAccelerator);
    using Destroy = decltype(&AVD_DestroyAVDAccelerator);
    Create createFn = nullptr;
    Destroy destroyFn = nullptr;

    SystemAMD() {
        // Apple owns the returned tables and may call through them during process teardown.
        auto *bundle = dlopen("/System/Library/Extensions/AMDRadeonVADriver2.bundle/Contents/MacOS/AMDRadeonVADriver2",
                              RTLD_LAZY | RTLD_LOCAL | RTLD_FIRST);
        if (bundle) {
            createFn = reinterpret_cast<Create>(dlsym(bundle, "AVD_CreateAVDAccelerator"));
            destroyFn = reinterpret_cast<Destroy>(dlsym(bundle, "AVD_DestroyAVDAccelerator"));
        }
    }

public:
    static const SystemAMD &instance() {
        static const SystemAMD driver;
        return driver;
    }

    static bool matches(io_service_t service) {
        CFTypeRef name = IORegistryEntryCreateCFProperty(service, CFSTR("IODVDBundleName"), nullptr, 0);
        if (!name)
            return false;
        const bool match = CFEqual(name, CFSTR("AMDRadeonVADriver2"));
        CFRelease(name);
        return match;
    }

    int create(Table **out, const Input *input, Reply *reply) const {
        return createFn && destroyFn ? createFn(out, input, reply) : Failed;
    }

    int destroy(Table *table) const {
        Dl_info creator {}, driver {};
        if (!createFn ||
            !destroyFn ||
            !dladdr(reinterpret_cast<void *>(createFn), &creator) ||
            !dladdr(reinterpret_cast<void *>(table->create), &driver) ||
            creator.dli_fbase != driver.dli_fbase)
            return Invalid;
        return destroyFn(table);
    }
};

}

int AVD_CreateAVDAccelerator(nvva::avd::Table **out, const nvva::avd::Input *input, nvva::avd::Reply *reply) {
    using namespace nvva::avd;
    if (!out)
        return Invalid;
    *out = nullptr;
    if (!reply || !input || !input->services || !input->services[0])
        return Invalid;
    const auto service = input->services[0];
    if (SystemAMD::matches(service))
        return SystemAMD::instance().create(out, input, reply);
    if (input->index || !(input->mask & 1U) || input->reserved[0] || input->reserved[1])
        return Invalid;
    uint32_t decodeClass = 0;
    const uint32_t mask = NVVADevice::decodeMask(service, &decodeClass);
    uint32_t encodeClass = 0;
    const uint32_t encodeMask = NVVADevice::encodeMask(service, &encodeClass);
    if (!mask && !encodeMask)
        return Invalid;
    std::unique_ptr<Accelerator> accelerator(new (std::nothrow)
                                                 Accelerator(mask, encodeMask, encodeClass, decodeClass));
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
    if (table->create != Driver::create)
        return SystemAMD::instance().destroy(table);
    if (!table->owner)
        return Invalid;
    auto *accelerator = static_cast<Accelerator *>(table->owner);
    if (&accelerator->table != table)
        return Invalid;
    delete accelerator;
    return Success;
}
