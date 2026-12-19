/* card_file_win32.h -- private Win32 binding. No CRT descriptor ownership,
 * duplication, payload I/O, mapping, driver probe or path-based reopen. */
#pragma once

#include "brt/card_file.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstring>
#include <io.h>

namespace brl::brt::card_file {
// The compatibility mmap may reopen the file by name. The private reader
// maps the exact CRT handle that passed the identity check instead.
inline void* map_main(int fd, std::int64_t bytes, MainReceipt& receipt) noexcept {
    if (fd < 0 || bytes <= 0 || std::uint64_t(bytes) > SIZE_MAX) return nullptr;
    const auto native = _get_osfhandle(fd);
    if (native == -1 || native == -2) return nullptr;
    HANDLE section = CreateFileMappingW(reinterpret_cast<HANDLE>(native), nullptr,
                                        PAGE_READONLY, 0, 0, nullptr);
    if (!section) return nullptr;
    void* view = MapViewOfFile(section, FILE_MAP_READ, 0, 0, static_cast<SIZE_T>(bytes));
    const bool closed = CloseHandle(section) != 0;
    receipt.mapping(view != nullptr, closed);
    // Even on section-close failure, pass the view back for checked unwind.
    return view;
}

namespace detail {

struct Win32 final {
    using Handle = HANDLE;
    bool valid(HANDLE h) const noexcept { return h && h != INVALID_HANDLE_VALUE; }

    HANDLE open(const wchar_t* path) const noexcept {
        // Restrict the initial spelling to the local catalog convention.
        // This check says nothing about the target of a junction.
        const wchar_t d = path[0];
        if (!((d >= L'A' && d <= L'Z') || (d >= L'a' && d <= L'z')) ||
            path[1] != L':' || (path[2] != L'\\' && path[2] != L'/')) return nullptr;
        const wchar_t root[] = {d, L':', L'\\', 0};
        if (GetDriveTypeW(root) != DRIVE_FIXED) return nullptr;
        // Follow junctions. Deny write and delete sharing from this very open.
        return CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    }

    bool protect(HANDLE h) const noexcept {
        return SetHandleInformation(h, HANDLE_FLAG_PROTECT_FROM_CLOSE, HANDLE_FLAG_PROTECT_FROM_CLOSE) != 0;
    }
    bool protected_only(HANDLE h) const noexcept {
        DWORD flags = 0;
        return GetHandleInformation(h, &flags) && flags == HANDLE_FLAG_PROTECT_FROM_CLOSE;
    }
    bool unprotect(HANDLE h) const noexcept {
        return SetHandleInformation(h, HANDLE_FLAG_PROTECT_FROM_CLOSE, 0) != 0;
    }
    bool close(HANDLE h) const noexcept { return CloseHandle(h) != 0; }

    bool read(HANDLE h, Stamp& out) const noexcept {
        if (!valid(h) || GetFileType(h) != FILE_TYPE_DISK) return false;
        wchar_t resolved[4096];
        constexpr DWORD capacity = sizeof resolved / sizeof *resolved;
        const DWORD n = GetFinalPathNameByHandleW(h, resolved, capacity,
                                                  VOLUME_NAME_GUID | FILE_NAME_NORMALIZED);
        Stamp s{};
        if (!n || n >= capacity || !volume_root({resolved, n}, s.volume) ||
            GetDriveTypeW(s.volume.data()) != DRIVE_FIXED) return false;
        s.fixed_disk = true;

        FILE_ID_INFO id{};
        FILE_STANDARD_INFO info{};
        FILE_BASIC_INFO basic{};
        if (!GetFileInformationByHandleEx(h, FileIdInfo, &id, sizeof id) ||
            !GetFileInformationByHandleEx(h, FileStandardInfo, &info, sizeof info) ||
            !GetFileInformationByHandleEx(h, FileBasicInfo, &basic, sizeof basic)) return false;
        if (basic.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_DEVICE |
                                    FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_OFFLINE)) return false;
        s.serial = id.VolumeSerialNumber;
        static_assert(sizeof id.FileId.Identifier == 16);
        std::memcpy(s.id.data(), id.FileId.Identifier, s.id.size());
        s.bytes = info.EndOfFile.QuadPart;
        s.links = info.NumberOfLinks;
        s.directory = info.Directory != 0;
        s.deleting = info.DeletePending != 0;
        s.created = basic.CreationTime.QuadPart;
        s.written = basic.LastWriteTime.QuadPart;
        s.changed = basic.ChangeTime.QuadPart;
        s.attributes = basic.FileAttributes;
        // Reading can itself affect last access. Never use it for stability.
        out = s;
        return true;
    }
};

}  // namespace detail

using WindowsOwner = Owner<detail::Win32>;

}  // namespace brl::brt::card_file
#endif
