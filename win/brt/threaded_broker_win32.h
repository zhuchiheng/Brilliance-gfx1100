/* Private W5. Only the pipe locator comes from the environment. Authenticate
 * its Windows server against the build's pinned broker before sending data.
 * A new channel cannot replace a lost channel during the same process. */
#pragma once

#include <windows.h>
#include <bcrypt.h>
#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string_view>

namespace brl::brt::threaded_broker {

struct Receipt {
    std::uint64_t incarnation, cap, committed, ranks;
};

inline bool valid_reply(const std::array<std::uint64_t, 8>& m, std::uint64_t sequence,
                        DWORD pid, std::uint64_t created, std::uint64_t cap,
                        std::uint64_t ranks, std::uint64_t incarnation) noexcept {
    return m[0] == 0x3157505435444552ULL && sequence && m[1] == sequence && m[2] &&
           (!incarnation || m[2] == incarnation) && pid && m[3] == pid &&
           created && m[4] == created && cap && cap <= INT64_MAX && m[5] == cap &&
           (ranks == 2 || ranks == 4) && m[6] == ranks && m[7] && m[7] <= cap;
}

class Channel final {
    HANDLE pipe_ = INVALID_HANDLE_VALUE, broker_ = nullptr, image_ = INVALID_HANDLE_VALUE;
    std::mutex lock_;
    std::uint64_t sequence_ = 0, id_ = 0, ranks_ = 0, cap_ = 0;
    bool lost_ = false;

    static bool matches(HANDLE file, std::string_view pin) noexcept {
        if (pin.size() != 64) return false;
        BCRYPT_ALG_HANDLE alg{};
        BCRYPT_HASH_HANDLE hash{};
        if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) return false;
        bool ok = BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0) >= 0;
        std::array<UCHAR, 16384> block{};
        while (ok) {
            DWORD n = 0;
            ok = ReadFile(file, block.data(), DWORD(block.size()), &n, nullptr) != FALSE;
            if (!ok || !n) break;
            ok = BCryptHashData(hash, block.data(), n, 0) >= 0;
        }
        UCHAR digest[32]{};
        ok = ok && BCryptFinishHash(hash, digest, sizeof digest, 0) >= 0;
        if (hash && BCryptDestroyHash(hash) < 0) ok = false;
        if (BCryptCloseAlgorithmProvider(alg, 0) < 0) ok = false;
        constexpr std::string_view hex = "0123456789abcdef";
        for (size_t i = 0; i < sizeof digest; ++i)
            if (pin[2*i] != hex[digest[i] >> 4] || pin[2*i+1] != hex[digest[i] & 15]) return false;
        return ok;
    }

    bool connect(std::string_view pin) noexcept {
        wchar_t name[256]{};
        DWORD n = GetEnvironmentVariableW(L"RED_W5_PIPE", name, 256);
        constexpr std::wstring_view prefix = L"\\\\.\\pipe\\RED-W5-";
        if (n != prefix.size() + 32 || !std::wstring_view(name, n).starts_with(prefix) ||
            std::wstring_view(name + prefix.size(), 32).find_first_not_of(L"0123456789abcdef") !=
                std::wstring_view::npos) return false;
        pipe_ = CreateFileW(name, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                            SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION, nullptr);
        ULONG pid = 0;
        if (pipe_ == INVALID_HANDLE_VALUE || !GetNamedPipeServerProcessId(pipe_, &pid) || !pid) return false;
        broker_ = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, pid);
        wchar_t path[32768]{};
        DWORD size = 32768;
        FILETIME parent{}, self{}, exit{}, kernel{}, user{};
        if (!broker_ || !GetProcessTimes(broker_, &parent, &exit, &kernel, &user) ||
            !GetProcessTimes(GetCurrentProcess(), &self, &exit, &kernel, &user) ||
            CompareFileTime(&parent, &self) >= 0 ||
            !QueryFullProcessImageNameW(broker_, 0, path, &size)) return false;
        image_ = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        return image_ != INVALID_HANDLE_VALUE && matches(image_, pin);
    }

    bool intact(std::uint64_t cap) const noexcept {
        BOOL member = TRUE;
        ULONG pid = 0;
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION lim{};
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION counts{};
        DWORD n = 0;
        return WaitForSingleObject(broker_, 0) == WAIT_TIMEOUT &&
               GetNamedPipeServerProcessId(pipe_, &pid) && pid == GetProcessId(broker_) &&
               IsProcessInJob(broker_, nullptr, &member) && !member &&
               QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &lim, sizeof lim, &n) &&
               n == sizeof lim && lim.JobMemoryLimit == cap &&
               lim.BasicLimitInformation.LimitFlags == (JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_ACTIVE_PROCESS) &&
               lim.BasicLimitInformation.ActiveProcessLimit == 1 &&
               QueryInformationJobObject(nullptr, JobObjectBasicAccountingInformation, &counts, sizeof counts, &n) &&
               n == sizeof counts && counts.ActiveProcesses == 1 && counts.TotalProcesses == 1 &&
               !counts.TotalTerminatedProcesses;
    }

public:
    Channel() = default;
    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;
    ~Channel() {
        if (pipe_ != INVALID_HANDLE_VALUE) CloseHandle(pipe_);
        if (broker_) CloseHandle(broker_);
        if (image_ != INVALID_HANDLE_VALUE) CloseHandle(image_);
    }

    std::optional<Receipt> sample(std::string_view pin, DWORD pid, std::uint64_t created,
                                  std::uint64_t cap, int initial_ranks) noexcept {
        std::lock_guard guard(lock_);
        if (lost_) return {};
        lost_ = true;
        if (!sequence_) {
            if ((initial_ranks != 2 && initial_ranks != 4) || !connect(pin)) return {};
            ranks_ = initial_ranks;
            cap_ = cap;
        } else if (initial_ranks || cap != cap_) return {};
        if (!intact(cap) || !++sequence_) return {};
        std::array<std::uint64_t, 8> reply{};
        DWORD n = 0;
        if (!WriteFile(pipe_, &sequence_, sizeof sequence_, &n, nullptr) || n != sizeof sequence_ ||
            !ReadFile(pipe_, reply.data(), sizeof reply, &n, nullptr) || n != sizeof reply ||
            !valid_reply(reply, sequence_, pid, created, cap, ranks_, id_) || !intact(cap)) return {};
        id_ = reply[2];
        lost_ = false;
        return Receipt{id_, cap_, reply[7], ranks_};
    }
};
}  // namespace brl::brt::threaded_broker
