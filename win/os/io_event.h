// Private to Windows overlapped file operations.
#pragma once
#include <windows.h>

namespace rad::os::detail {

// A shared file handle can be signalled by another worker. Never let a
// missing per-thread event turn a request into a wait on that handle.
// A cached null must report an error even if the last Win32 call succeeded.
template<class Submit>
BOOL submit_io(HANDLE event, OVERLAPPED& ov, Submit submit) {
    if (!event || event == INVALID_HANDLE_VALUE) {
        SetLastError(ERROR_GEN_FAILURE);
        return FALSE;
    }
    ov.hEvent = event;
    return submit(&ov);
}

}  // namespace rad::os::detail
