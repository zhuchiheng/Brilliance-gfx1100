#pragma once

#include <dlfcn.h>
#ifdef _WIN32
#include "plugin_abi_check.h"
#endif

namespace rad {

inline void* plugin_dlopen(const char* path, int flags) {
    void* handle = dlopen(path, flags);
#ifdef _WIN32
    if (handle) {
        if (const auto check = check_open_plugin(handle); !check) {
            const std::string error = check.message(handle, path);
            dlclose(handle);
            std::fprintf(stderr, "%s\n", error.c_str());
            brl_set_dlerror(error.c_str());
            return nullptr;
        }
    }
#endif
    return handle;
}

}
