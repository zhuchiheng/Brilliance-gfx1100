// Device-free checks for positional I/O on shared Windows handles.
#include "rad_test.h"
#include "os/os.h"
#include "os/io_event.h"
#include <array>
#include <barrier>
#include <thread>

TEST(io_event_missing_never_submits_on_cached_failure) {
    OVERLAPPED ov{};
    int calls = 0;
    auto submit = [&](OVERLAPPED*) {
        ++calls;
        return TRUE;
    };
    for (HANDLE missing : {HANDLE{}, HANDLE{}, INVALID_HANDLE_VALUE}) {
        SetLastError(ERROR_IO_PENDING);
        const BOOL submitted = rad::os::detail::submit_io(missing, ov, submit);
        const DWORD error = GetLastError();
        CHECK(!submitted && error == ERROR_GEN_FAILURE && !ov.hEvent && !calls);
    }
    HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    REQUIRE(event);
    const BOOL ok = rad::os::detail::submit_io(event, ov, submit);
    CHECK(ok && calls == 1 && ov.hEvent == event);
    CHECK(CloseHandle(event));
}

TEST(io_event_concurrent_readers_share_only_the_file) {
    using rad::os::File;
    File file = File::open(rad::os::exe_path(), File::Read);
    REQUIRE(file.valid() && file.size() >= 8192);
    using Block = std::array<unsigned char, 4096>;
    Block expected[2]{}, observed[2]{};
    REQUIRE(file.read_exact(expected[0].data(), 4096, 0) == 0);
    REQUIRE(file.read_exact(expected[1].data(), 4096, 4096) == 0);
    REQUIRE(expected[0] != expected[1]);
    std::barrier start(2);
    int status[2]{-1, -1};
    auto read = [&](int i) {
        start.arrive_and_wait();
        status[i] = file.read_exact(observed[i].data(), 4096, 4096 * i);
    };
    std::thread other(read, 1);
    read(0);
    other.join();
    CHECK(status[0] == 0 && status[1] == 0);
    CHECK(observed[0] == expected[0] && observed[1] == expected[1]);
    CHECK(file.close_checked());
}

RAD_TEST_MAIN()
