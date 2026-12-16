#pragma once

#include "abi_layout_compat.h"
#include <cstdio>
#include <string>
#include <dlfcn.h>

namespace rad {

enum class AbiFailure {
    none, missing_version, version, missing_sdk, response_size, magic, descriptor_size,
    epoch, baseline, probe, context, batch, missing_layout, layout
};

struct PluginAbiCheck {
    AbiFailure failure = AbiFailure::none;
    uint64_t actual = 0, expected = 0;

    explicit operator bool() const { return failure == AbiFailure::none; }

    std::string reason() const {
        const auto got = std::to_string(actual), need = std::to_string(expected);
        const char* record = nullptr;
        switch (failure) {
        case AbiFailure::none: return {};
        case AbiFailure::missing_version: return "exports no rad_plugin_abi_version";
        case AbiFailure::version: return "built against ABI version " + got + "; this engine is version " + need;
        case AbiFailure::missing_sdk: return "reports Radiance ABI " + got + " but lacks brl_plugin_sdk_v1";
        case AbiFailure::response_size: record = "Brilliance SDK descriptor"; break;
        case AbiFailure::magic: return "invalid Brilliance SDK magic " + got + "; expected BRL1";
        case AbiFailure::descriptor_size: record = "embedded descriptor length"; break;
        case AbiFailure::epoch: return "Brilliance SDK ABI " + got + "; expected " + need;
        case AbiFailure::baseline: return "descriptor reports Radiance ABI " + got + "; export reports " + need;
        case AbiFailure::probe: record = "RadArchProbe"; break;
        case AbiFailure::context: record = "RadBuildCtx"; break;
        case AbiFailure::batch: record = "RadBatch"; break;
        case AbiFailure::missing_layout: return "exports no rad_plugin_abi_layout";
        case AbiFailure::layout: {
            char hashes[128];
            std::snprintf(hashes, sizeof hashes, "another layout (fingerprint %016llx, this engine's %016llx)",
                          (unsigned long long)actual, (unsigned long long)expected);
            return hashes;
        }
        }
        return std::string(record) + " is " + got + " bytes; expected " + need;
    }

    std::string message(void* handle, const char* path) const {
        std::string file = path;
#ifdef _WIN32
        Dl_info module{};
        if (dladdr(handle, &module) && module.dli_fname && *module.dli_fname && file != module.dli_fname)
            file += "' (resolved to '" + std::string(module.dli_fname) + "')";
        else file += "'";
        return "plugin '" + file + " refused: " + reason() + "; need Brilliance SDK ABI " +
               std::to_string(BRL_PLUGIN_ABI_VERSION) + " (Radiance " + std::to_string(RAD_ABI_VERSION) +
               "). Rebuild with this engine's Windows SDK or remove this DLL.";
#else
        (void)handle;
        return "plugin '" + file + "' refused: " + reason() + ". Rebuild against this engine's abi/ headers.";
#endif
    }
};

template<class Lookup>
PluginAbiCheck check_plugin_abi(Lookup lookup) {
    const auto version = reinterpret_cast<uint32_t (*)()>(lookup("rad_plugin_abi_version"));
    if (!version) return {AbiFailure::missing_version};
    const uint32_t baseline = version();
    if (baseline != RAD_ABI_VERSION) return {AbiFailure::version, baseline, RAD_ABI_VERSION};
#ifdef _WIN32
    const auto query = reinterpret_cast<decltype(&brl_plugin_sdk_v1)>(lookup("brl_plugin_sdk_v1"));
    if (!query) return {AbiFailure::missing_sdk, baseline};
    uint8_t bytes[BRL_PLUGIN_SDK_V1_BYTES]{};
    const uint32_t count = query(bytes, sizeof bytes);
    if (count != sizeof bytes) return {AbiFailure::response_size, count, sizeof bytes};
    struct Word { AbiFailure failure; uint32_t expected; };
    const Word words[] = {
        {AbiFailure::magic, BRL_PLUGIN_SDK_V1_MAGIC}, {AbiFailure::descriptor_size, sizeof bytes},
        {AbiFailure::epoch, BRL_PLUGIN_ABI_VERSION}, {AbiFailure::baseline, baseline},
        {AbiFailure::probe, sizeof(RadArchProbe)}, {AbiFailure::context, sizeof(RadBuildCtx)},
        {AbiFailure::batch, sizeof(RadBatch)}
    };
    static_assert(sizeof words / sizeof *words * 4 == sizeof bytes);
    const uint8_t* next = bytes;
    for (const Word& word : words) {
        uint32_t value = 0;
        for (unsigned shift = 0; shift < 32; shift += 8) value |= uint32_t(*next++) << shift;
        if (value != word.expected) return {word.failure, value, word.expected};
    }
#endif
    const auto layout = reinterpret_cast<uint64_t (*)()>(lookup("rad_plugin_abi_layout"));
    if (!layout) return {AbiFailure::missing_layout};
    const uint64_t hash = layout();
    if (!plugin_abi_layout_matches(hash)) return {AbiFailure::layout, hash, rad_abi_layout()};
    return {};
}

inline PluginAbiCheck check_open_plugin(void* handle) {
    return check_plugin_abi([handle](const char* name) { return dlsym(handle, name); });
}

}
