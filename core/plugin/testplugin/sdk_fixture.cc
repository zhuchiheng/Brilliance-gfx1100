#include "rad_abi_layout.h"

static int calls;

extern "C" {
uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }

#if !defined(RADTEST_vanilla) && !defined(RADTEST_untagged)
uint32_t brl_plugin_sdk_v1(void* dst, uint32_t capacity) {
    if (!dst || capacity < BRL_PLUGIN_SDK_V1_BYTES) return BRL_PLUGIN_SDK_V1_BYTES;
    auto* bytes = static_cast<uint8_t*>(dst);
    brl_write_plugin_sdk_v1(bytes, capacity);
#if defined(RADTEST_magic)
    bytes[0] = 0;
#elif defined(RADTEST_short)
    return 12;
#elif defined(RADTEST_probe)
    bytes[16] = 192;
#elif defined(RADTEST_batch)
    bytes[24] = 40;
#endif
    return BRL_PLUGIN_SDK_V1_BYTES;
}
#endif

uint64_t rad_plugin_abi_layout(void) {
#if defined(RADTEST_vanilla)
    return 0xf522516bd1b5d30bull;
#elif defined(RADTEST_padding)
    return 0x9590ed9d8b3fea05ull;
#else
    return rad_abi_layout();
#endif
}

int radtest_metadata_calls(void) { return calls; }
const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info{RAD_PLUGIN_KERNEL, "sdk_spy", "1", "spy", "host"};
    ++calls;
    return &info;
}
int rad_plugin_option_count(void) { ++calls; return 0; }
const RadOptionSpec* rad_plugin_option_at(int) { ++calls; return nullptr; }
int rad_plugin_open(void) { ++calls; return RAD_OK; }
int rad_kernel_schema_count(void) { ++calls; return 0; }
const RadOpSchema* rad_kernel_schema_at(int) { ++calls; return nullptr; }

#if defined(RADTEST_hostgap)
/* Brilliance: a valid SDK plugin that also calls a host function no executable exports. Its
 * import library (core/plugin/testplugin/CMakeLists.txt) names brl_radtest_absent_host_export in
 * brilliance_host.dll, the module every plugin delay-loads the host ABI from, so it lands in the
 * delay-import table the loader's missing_host_imports reads. Never called: the loader refuses the
 * DLL before any metadata, and the reference only has to be linked. */
int brl_radtest_absent_host_export(void);
int radtest_hostgap_call(void) { return brl_radtest_absent_host_export(); }
#endif
}
