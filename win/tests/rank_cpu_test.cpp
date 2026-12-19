// Host-only fixtures for the production physical core selector.
#include "rad_test.h"
#include "os/rank_cpu.h"
#if defined(_WIN32)
#include "os/os.h"
#include <windows.h>
#include <barrier>
#include <thread>
#include <string>
#endif

namespace {
using rad::os::RankCpuTopology;
using rad::os::select_rank_cpu;

#if defined(_WIN32)
TEST(rank_cpu_openmp_first_use_keeps_physical_cores) {
    // Exercise the actual adjacent Windows runtime, if present. No plugin,
    // GPU or host-wide environment change. Use fresh foreign workers.
    wchar_t image[32768]{};
    const DWORD n = GetModuleFileNameW(nullptr, image, 32768);
    REQUIRE(n && n < 32768);
    std::wstring path(image, n);
    path.resize(path.find_last_of(L"\\/") + 1);
    path += L"libomp.dll";
    if (GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES) SKIP("serial build");
    HMODULE omp = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                                       LOAD_LIBRARY_SEARCH_SYSTEM32);
    REQUIRE(omp != nullptr);
    using Query = int (__cdecl*)();
    auto query = (Query)(void*)GetProcAddress(omp, "omp_get_max_threads");
    REQUIRE(query != nullptr);
    DWORD_PTR masks[2]{};
    int cpus[2]{-1, -1};
    std::barrier gate(2);
    auto run = [&](int i) {
        auto binding = rad::os::bind_rank_thread(i, 2);
        cpus[i] = binding.cpu;
        gate.arrive_and_wait();
        GROUP_AFFINITY current{};
        if (query() > 0 && GetThreadGroupAffinity(GetCurrentThread(), &current))
            masks[i] = current.Mask;
    };
    std::thread first(run, 0), second(run, 1);
    first.join();
    second.join();
    FreeLibrary(omp);
    if (cpus[0] < 0 || cpus[1] < 0) SKIP("requires two eligible physical cores");
    CHECK(cpus[0] != cpus[1]);
    CHECK(masks[0] == (DWORD_PTR{1} << cpus[0]));
    CHECK(masks[1] == (DWORD_PTR{1} << cpus[1]));
}

TEST(rank_cpu_worker_restores_dispatch_affinity) {
    // Change the disposable worker only. Never alter the test process or
    // assume the host has SMT, four cores, or an unrestricted affinity mask.
    DWORD_PTR proc = 0, active = 0;
    REQUIRE(GetProcessAffinityMask(GetCurrentProcess(), &proc, &active));
    if (GetActiveProcessorGroupCount() != 1 || !(proc & (proc - 1)))
        SKIP("requires two logical CPUs in one processor group");
    bool exercised = false, restored = false;
    std::thread worker([&] {
        GROUP_AFFINITY old{};
        if (!GetThreadGroupAffinity(GetCurrentThread(), &old)) return;
        const auto allowed = old.Mask & proc;
        if (!(allowed & (allowed - 1))) return;
        const DWORD_PTR target = allowed & (~allowed + 1);
        const auto other = allowed ^ target;
        int cpu = 0;
        while (!(target & (DWORD_PTR{1} << cpu))) ++cpu;
        rad::os::RankBinding binding{0, cpu, proc, old.Mask};
        if (!SetThreadAffinityMask(GetCurrentThread(), other)) return;
        exercised = true;
        binding.check("fixture");
        binding.check("unchanged");
        GROUP_AFFINITY current{};
        restored = binding.repairs == 1 && GetThreadGroupAffinity(GetCurrentThread(), &current) &&
                   current.Group == 0 && current.Mask == target;
    });
    worker.join();
    CHECK(exercised);
    CHECK(restored);
    DWORD_PTR after = 0;
    REQUIRE(GetProcessAffinityMask(GetCurrentProcess(), &after, &active));
    CHECK(proc == after);
}
#endif

TEST(rank_cpu_global_order_tp2_tp4) {
    // Non-adjacent siblings, deliberately shuffled. Every PPC child has local
    // position zero and independently enumerates the same physical cores.
    const RankCpuTopology a{0xff, 0xff, 0xff, {0x44, 0x11, 0x88, 0x22}, 4};
    const RankCpuTopology b{0xff, 0xff, 0xff, {0x88, 0x22, 0x11, 0x44}, 4};
    for (int world = 2; world <= 4; world += 2) {
        uint64_t taken = 0;
        for (int rank = 0; rank < world; ++rank) {
            const auto x = select_rank_cpu(a, rank, world);
            const auto y = select_rank_cpu(b, rank, world);
            REQUIRE(!x.why && !y.why);
            CHECK(x.cpu == rank);
            CHECK(x.cpu == y.cpu);
            CHECK(x.siblings == (0x11ull << rank));
            CHECK(x.siblings == y.siblings);
            CHECK(!(taken & x.siblings));
            taken |= x.siblings;
        }
    }
}

TEST(rank_cpu_masks_and_smt) {
    // A process may see only one sibling. Keep the full mask for evidence.
    RankCpuTopology t{0xff, 0xb2, 0xff, {0xc0, 0x30, 0x0c, 0x03}, 4};
    auto x = select_rank_cpu(t, 0, 2);
    CHECK(x.cpu == 1 && x.siblings == 3);
    x = select_rank_cpu(t, 1, 2);
    CHECK(x.cpu == 4 && x.siblings == 0x30);
    CHECK(select_rank_cpu(t, 0, 4).why != nullptr);   // four logical, three physical
    t.thread = 0xa2;
    CHECK(select_rank_cpu(t, 1, 2).cpu == 5);
    t.thread = 0xb0;   // don't shift rank zero onto rank one's core
    CHECK(select_rank_cpu(t, 0, 2).why != nullptr);
    CHECK(select_rank_cpu(t, 1, 2).cpu == 4);
    t.thread = 0x30;
    CHECK(select_rank_cpu(t, 1, 2).why != nullptr);
    t.process = t.thread = 3;
    CHECK(select_rank_cpu(t, 0, 2).why != nullptr);   // two siblings only
}

TEST(rank_cpu_sparse_and_high_bit) {
    constexpr uint64_t top = uint64_t{1} << 63;
    const RankCpuTopology t{top | 0x15, top | 0x15, top | 0x15, {top, 4, 1, 16}, 4};
    const auto last = select_rank_cpu(t, 3, 4);
    CHECK(last.cpu == 63 && last.siblings == top);
    CHECK(select_rank_cpu(t, 1, 4).cpu == 2);
}

TEST(rank_cpu_hybrid) {
    // Two fast SMT cores interleaved with four single-thread cores.
    // The efficient cores have lower logical IDs. The rank order must
    // prefer faster cores even if the OS enumerates them last.
    RankCpuTopology t{0xff, 0xff, 0xff, {1, 4, 8, 32, 0x90, 0x42}, 6,
                      {0, 1, 1, 0, 2, 2}};
    CHECK(select_rank_cpu(t, 0, 2).cpu == 1);
    CHECK(select_rank_cpu(t, 1, 2).cpu == 4);
    CHECK(select_rank_cpu(t, 2, 4).cpu == 2);
    CHECK(select_rank_cpu(t, 3, 4).cpu == 3);
    t.process = 0x2d;  // only efficient cores allowed
    CHECK(select_rank_cpu(t, 0, 4).cpu == 2);
    CHECK(select_rank_cpu(t, 3, 4).cpu == 5);
}

TEST(rank_cpu_mixed_sibling_widths) {
    // Core Ultra 9 185H topology sampled on Linux. The first core's
    // siblings are 0 and 5. The last ten cores have no SMT sibling.
    const RankCpuTopology t{0x3fffff, 0x3fffff, 0x3fffff,
        {0x21, 0x06, 0x18, 0xc0, 0x300, 0xc00, 0x1000, 0x2000, 0x4000,
         0x8000, 0x10000, 0x20000, 0x40000, 0x80000, 0x100000, 0x200000}, 16};
    const int expected[] = {0, 1, 3, 6};
    for (int rank = 0; rank < 4; ++rank)
        CHECK(select_rank_cpu(t, rank, 4).cpu == expected[rank]);
}

TEST(rank_cpu_reject_invalid_snapshots) {
    RankCpuTopology t{15, 15, 15, {3, 12}, 2};
    CHECK(select_rank_cpu(t, 0, 1).why != nullptr);
    CHECK(select_rank_cpu(t, 0, 3).why != nullptr);
    CHECK(select_rank_cpu(t, -1, 2).why != nullptr);
    CHECK(select_rank_cpu(t, 2, 2).why != nullptr);
    t.count = 65;
    CHECK(select_rank_cpu(t, 0, 2).why != nullptr);
    t.count = 0;
    CHECK(select_rank_cpu(t, 0, 2).why != nullptr);
    t.count = 2;
    t.cores[1] = 0;
    CHECK(select_rank_cpu(t, 0, 2).why != nullptr);
    t.cores[1] = 14;   // overlap
    CHECK(select_rank_cpu(t, 0, 2).why != nullptr);
    t.cores[1] = 4;    // incomplete
    CHECK(select_rank_cpu(t, 0, 2).why != nullptr);
    t.cores[1] = 28;   // outside active mask
    CHECK(select_rank_cpu(t, 0, 2).why != nullptr);
    t.cores[1] = 12;
    t.process = 31;
    CHECK(select_rank_cpu(t, 0, 2).why != nullptr);
    t.process = 0;
    CHECK(select_rank_cpu(t, 0, 2).why != nullptr);
    t.process = 15;
    t.thread = 0;
    CHECK(select_rank_cpu(t, 0, 2).why != nullptr);
}

}  // namespace

RAD_TEST_MAIN()
