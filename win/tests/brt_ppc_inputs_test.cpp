/* Synthetic only. No profile fixture root, model, plugin or device dependency. */
#if defined(_WIN32)
#include "rad_test.h"
#include "brt/ppc_inputs_win32.h"

#include <fstream>
#include <limits>

namespace {
namespace pi = brl::brt::ppc_inputs;
namespace d = brl::brt::ppc_inputs::detail;
namespace cf = brl::brt::card_file;

TEST(ppc_inputs_tables_hash_exact_ranges_and_refuse_missing_sections) {
    std::array<uint8_t, 1024> buf{};
    RadFileHeader h{};
    h.magic = RAD_MAGIC;
    h.version = RAD_FORMAT_VER;
    h.file_bytes = buf.size();
    h.str_off = 248;
    h.str_bytes = 7;
    h.meta_off = 256;
    h.meta_count = 1;
    h.dir_off = 768;  // simulate an appended directory
    h.dir_count = 1;
    h.data_off = 512;
    h.data_bytes = 256;
    std::memcpy(buf.data(), &h, sizeof h);
    pi::Tables expected{}, got{};
    REQUIRE(d::hash(buf.data(), 248, expected.header));
    REQUIRE(d::hash(buf.data() + 768, 136, expected.directory));
    REQUIRE(d::hash(buf.data() + 256, 24, expected.metadata));
    REQUIRE(d::hash(buf.data() + 248, 7, expected.strings));
    REQUIRE(d::tables(buf, got));
    CHECK(got == expected);
    CHECK(!d::pinned(d::ernie, got));
    CHECK(!d::pinned(d::glm, got));
    for (const size_t i : {247, 254, 279, 903}) {
        buf[i] ^= 1;
        REQUIRE(d::tables(buf, got));
        CHECK(got != expected);
        buf[i] ^= 1;
    }
    for (const size_t i : {255, 280, 512, 767, 904}) buf[i] ^= 1;
    REQUIRE(d::tables(buf, got));
    CHECK(got == expected);

    const auto reject = [&](auto change) {
        auto bad = h;
        change(bad);
        std::memcpy(buf.data(), &bad, sizeof bad);
        got = expected;
        CHECK(!d::tables(buf, got));
        CHECK(got == pi::Tables{});
    };
    reject([](auto& x) { x.magic = 0; });
    reject([](auto& x) { ++x.file_bytes; });
    reject([](auto& x) { x.str_bytes = 0; });
    reject([](auto& x) { x.dir_off = 767; });
    reject([](auto& x) { x.meta_count = UINT64_MAX; });
    reject([](auto& x) { x.meta_off = 247; });
    reject([](auto& x) { x.dir_count = 0; });
    reject([](auto& x) { x.data_bytes = UINT64_MAX; });
    CHECK(!d::tables({}, got));
}

TEST(ppc_inputs_template_source_and_effective_bytes) {
    // SHA-256 of "abc". Only the pure byte matcher takes synthetic pins.
    for (const bool external : {true, false}) {
        auto layout = external ? d::ernie : d::glm;
        layout.chat_bytes = 3;
        layout.chat = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        pi::Evidence e;
        const std::optional<std::string_view> abc{"abc"};
        const auto match = [&](std::string_view inside, std::optional<std::string_view> outside) {
            return d::template_bytes(layout, inside, outside, e);
        };
        REQUIRE(match(external ? "" : "abc", external ? abc : std::nullopt));
        CHECK(e.source == (external ? pi::Source::External : pi::Source::Vocabulary));
        CHECK(e.chat != pi::Digest{});
        CHECK(!match("", std::nullopt));
        CHECK(!match("abc", abc));
        CHECK(!match("abc", std::string_view{}));
        CHECK(!match(external ? "abc" : "", external ? std::nullopt : abc));
        CHECK(!match(external ? "" : "abd", external ? std::optional<std::string_view>{"abd"} : std::nullopt));
        CHECK(e.chat == pi::Digest{} && e.source == pi::Source::Missing);
    }
    CHECK(d::effective(pi::Source::External, "a\r\nb\r\n") == "a\nb");
    CHECK(d::effective(pi::Source::Vocabulary, "a\r\nb\r\n") == "a\r\nb\r\n");
    CHECK(d::effective(pi::Source::External, "  \r\n").empty());
    CHECK(d::effective(pi::Source::Missing, "abc").empty());
}

TEST(ppc_inputs_stamp_requires_full_id_and_exact_time) {
    d::Stamp s{};
    s.volume[0] = L'v';
    s.fixed_disk = true;
    s.links = s.attributes = 1;
    s.serial = s.created = s.changed = 1;
    s.written = 116444736000000007ll;
    s.bytes = 53;
    s.id[0] = 1;
    s.id[1] = 2;
    brl::brt::ppc_profiles::RecordedFile record;
    REQUIRE(d::recorded(s, record));
    CHECK(record.bytes == 53 && record.file_id == 513 && record.mtime_ns == 700);
    s.id[8] = 1;
    CHECK(!d::recorded(s, record));
    CHECK(record.file_id == 0);
    s.id[8] = 0;
    s.links = 2;
    CHECK(!d::recorded(s, record));
    s.links = 1;
    s.written = INT64_MAX;
    CHECK(!d::recorded(s, record));
    s.written = 116444736000000000ll;
    CHECK(!d::recorded(s, record));
}

TEST(ppc_inputs_trunk_excludes_draft_dense_duplicate_and_invalid_rows) {
    for (auto l : {d::ernie, d::glm}) {
        l.rows = 2;
        const std::vector<RadFileProfile> rows{{l.first, 0, 1.f, 0.f},
                                              {l.trunk - 1, l.experts - 1, 1.f, 0.f}};
        REQUIRE(d::rows_valid(l, l.trunk, rows));
        CHECK(!d::rows_valid(l, l.trunk + 1, rows));
        CHECK(!d::rows_valid(l, l.trunk, {}));
        const auto reject = [&](auto change) {
            auto x = rows;
            change(x);
            CHECK(!d::rows_valid(l, l.trunk, x));
            CHECK(!d::same_rows(rows, x));
        };
        reject([](auto& x) { --x[0].layer; });
        reject([](auto& x) { ++x[1].layer; });
        reject([](auto& x) { ++x[1].expert; });
        reject([](auto& x) { x[0].expert = -1; });
        reject([](auto& x) { x[1] = x[0]; });
        reject([](auto& x) { x[0].share = std::numeric_limits<float>::quiet_NaN(); });
        reject([](auto& x) { x[0].share = 0; });
    }
}

bool synthetic_reader(void* raw, int fd, int64_t bytes) noexcept {
    const auto h = fd < 0 ? -1 : _get_osfhandle(fd);
    return h != -1 && h != -2 && static_cast<d::Locked*>(raw)->check(
        cf::Reader::Main, reinterpret_cast<HANDLE>(h), bytes);
}

TEST(ppc_inputs_rank_use_and_checked_mapping_lifetime) {
    // A header and one NUL, with no weights, vocab or tables. This can
    // exercise the native mapping and consumption comparator, never admission.
    radtest::TempDir dir("inputs", false, true);
    const auto name = std::filesystem::absolute(dir.path + "/blank.bin").lexically_normal().string();
    RadFileHeader h{};
    h.magic = RAD_MAGIC;
    h.version = RAD_FORMAT_VER;
    h.file_bytes = sizeof h + 1;
    h.str_off = sizeof h;
    h.str_bytes = 1;
    std::ofstream output(name, std::ios::binary);
    output.write(reinterpret_cast<const char*>(&h), sizeof h);
    output.put('\0');
    output.close();
    REQUIRE(output.good());
    d::Locked lock;
    REQUIRE(lock.acquire(name));
    pi::Digest raw{};
    std::string bytes;
    REQUIRE(lock.text(bytes, raw));
    CHECK(bytes.size() == sizeof h + 1 && raw != pi::Digest{});
    cf::MainReceipt receipt;
    rad::RadFile file;
    REQUIRE(file.open_checked(name.c_str(), &lock, synthetic_reader, &receipt) == RAD_OK);
    REQUIRE(receipt.ready() && !receipt.complete());
    REQUIRE(file.check_main(&lock, synthetic_reader));
    pi::Tables tables{};
    CHECK(!d::tables({file.base(), static_cast<size_t>(file.size())}, tables));

    rad::fleet::FleetConfig fleet;
    auto& original = fleet.models.emplace_back().cfg;
    original.process_per_card = true;
    original.model = name;
    original.served_model_name = "fixture";
    original.expert_profile = "map";
    original.tp = 4;
    auto config = original;
    config.ppc_rank = 2;
    const std::vector<RadFileProfile> rows{{3, 1, 1.f, 0.f}};
    auto actual = rows;
    const pi::Reader reader{fleet, file, rows, 45, pi::Source::Vocabulary, "xyz"};
    pi::RankUse use{config, file, "glm5next", std::string_view{}, actual, 45,
                    pi::Source::Vocabulary, "xyz"};
    pi::Evidence e;
    e.arch = "glm5next";
    e.quant = "";
    e.trunk = 45;
    e.rows = 1;
    e.source = pi::Source::Vocabulary;
    e.binding = raw;
    // A structurally matching observation alone cannot mint a rank receipt.
    pi::Owner unbound;
    pi::RankEvidence stale{2, e};
    CHECK(!unbound.rank_evidence(use, raw, stale));
    CHECK(stale.rank == -1 && stale.inputs == pi::Evidence{});
    CHECK(!unbound.finish().intact);
    const auto match = [&] { return d::consumed(2, reader, use, e, raw); };
    REQUIRE(match());
    CHECK(!d::consumed(2, reader, use, e, {}));
    CHECK(!d::consumed(1, reader, use, e, raw));
    use.quant.reset();
    CHECK(!match());
    use.quant = std::string_view{};
    use.source = pi::Source::External;
    CHECK(!match());
    use.source = pi::Source::Vocabulary;
    actual.front().share = 0.5f;
    CHECK(!match());
    actual.front().share = 1.f;
    use.effective_chat = "xy";
    CHECK(!match());
    use.effective_chat = "xyz";
    config.override_chat_template = "extra";
    CHECK(!match());
    config.override_chat_template.clear();
    REQUIRE(match());
    REQUIRE(lock.stable() && file.check_main(&lock, synthetic_reader));
    file.close();
    CHECK(!match());
    CHECK(receipt.complete() && !receipt.ready());
    REQUIRE(lock.stable());
    const auto end = lock.finish();
    CHECK(end.intact && end.released);
    CHECK(!lock.finish().released);
}

TEST(ppc_inputs_missing_evidence_is_sticky_and_finish_is_once) {
    pi::Owner owner;
    pi::Evidence stale;
    stale.binding[0] = 1;
    CHECK(!owner.evidence(stale));
    CHECK(stale == pi::Evidence{});
    CHECK(!owner.reader());
    CHECK(!owner.open("unknown", "C:\\profiles", "C:\\build", -1));
    const auto end = owner.finish();
    CHECK(!end.intact && end.released);
    CHECK(!owner.finish().released);
    CHECK(!owner.reader());
    CHECK(!owner.evidence(stale));
    pi::Owner fresh;
    CHECK(!fresh.open("C:\\fixture\\red\\unlisted.yaml", "C:\\fixture", "C:\\build", 0));
    CHECK(!fresh.finish().intact);
}
}  // namespace

RAD_TEST_MAIN()
#endif
