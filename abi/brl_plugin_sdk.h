#ifndef BRL_PLUGIN_SDK_H
#define BRL_PLUGIN_SDK_H

#include "rad_builder.h"
#include "rad_runtime.h"
#include <stdint.h>

#define BRL_PLUGIN_ABI_VERSION 2u
#define BRL_PLUGIN_SDK_V1_BYTES 28u
#define BRL_PLUGIN_SDK_V1_MAGIC 0x314c5242u

#ifdef __cplusplus
extern "C" {
#endif

uint32_t brl_plugin_sdk_v1(void* dst, uint32_t capacity);

static inline uint32_t brl_write_plugin_sdk_v1(void* dst, uint32_t capacity) {
    if (dst && capacity >= BRL_PLUGIN_SDK_V1_BYTES) {
        const uint32_t words[] = { BRL_PLUGIN_SDK_V1_MAGIC, BRL_PLUGIN_SDK_V1_BYTES,
            BRL_PLUGIN_ABI_VERSION, RAD_ABI_VERSION, sizeof(RadArchProbe), sizeof(RadBuildCtx),
            sizeof(RadBatch) };
        uint8_t* bytes = (uint8_t*)dst;
        for (uint32_t index = 0; index < BRL_PLUGIN_SDK_V1_BYTES; ++index)
            bytes[index] = (uint8_t)(words[index / 4] >> (8 * (index % 4)));
    }
    return BRL_PLUGIN_SDK_V1_BYTES;
}

#ifdef __cplusplus
}
#endif

#define BRL_PLUGIN_SDK_EXPORT \
    uint32_t brl_plugin_sdk_v1(void* dst, uint32_t capacity) { \
        return brl_write_plugin_sdk_v1(dst, capacity); \
    }

#endif
