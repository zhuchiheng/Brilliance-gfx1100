/* Read the fixtures staged by CMake, never a model or DLL. */
#include "rad_test.h"
#include "brt/rank_inputs.h"
#include "brt/ppc_profiles.h"
#include "brt/ppc_expert_win32.h"
#include "brt/ppc_rank_win32.h"

#include <fstream>
#include <iterator>
#include <utility>

namespace {
namespace profiles = brl::brt::ppc_profiles;
using profiles::Family;

struct Fixture {
    rad::fleet::FleetConfig fleet;
    profiles::Inputs inputs;
    Family result() const { return profiles::classify(fleet, inputs); }
};

bool read_fixture(const std::string& name, std::string& text, brl::brt::ppc_launch::Digest& digest) {
    std::ifstream file(name, std::ios::binary);
    if (!file) return false;
    text.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    brl::brt::ppc_identity::detail::Sha hash;
    return !file.bad() && !text.empty() && hash.raw(text.data(), text.size()) && hash.finish(digest);
}

bool parse_fixture(bool ernie, Fixture& x) {
    const std::string yaml = ernie ? "ernie55-4card-iq3rs-ppc-dspark-b32.yaml"
                                   : "glm53-flash-4card-ppc-decode-mtp-b32.yaml";
    const std::string expert = ernie ? "ernie55-expert-profile.json" : "glm53-expert-profile.json";
    std::string text, map;
    auto& in = x.inputs;
    if (!read_fixture("ppc-fixtures/" + yaml, text, in.profile_sha) ||
        !read_fixture("ppc-fixtures/" + expert, map, in.expert_sha)) return false;
    in.expert_bytes = map.size();
    // Synthetic absolute roots and metadata. Only the two small files above are read.
    in.profiles_root = "C:\\fixture\\profiles";
    in.build_root = "C:\\fixture\\build";
    if (ernie) {
        in.model = {128977899840ull, 1796593064914612700ull, 1125899906848772ull};
        in.external_template = profiles::RecordedFile{3114, 1795975401359288800ull, 4785074604542841ull};
    } else {
        in.model = {174594022936ull, 1796733103600070200ull, 1125899906846774ull};
    }
    const auto path = in.profiles_root + "\\red\\" + yaml;
    if (rad::fleet::parse(text, path, &x.fleet) != RAD_OK || x.fleet.models.size() != 1) return false;
    rad::fleet::resolve_beside(path, &x.fleet);
    // Reproduce the launcher's RADIANCE_HOME result without changing process state.
    auto& c = x.fleet.models.front().cfg;
    c.radiance_home = ernie ? "C:\\fixture\\build\\radiance_home_ernie55;C:\\fixture\\build\\radiance_home"
                           : "C:\\fixture\\build\\radiance_home";
    c.given["--radiance-home"] = "environment (RADIANCE_HOME)";
    return true;
}

TEST(threaded_broker_text_profile_is_exact_and_bounded) {
    namespace guard = brl::brt::rank_inputs::detail;
    std::string text;
    brl::brt::ppc_launch::Digest sha;
    const std::string path = "ppc-fixtures/deepseek41-1214-2card.yaml";
    REQUIRE(read_fixture(path, text, sha));
    rad::fleet::FleetConfig fc;
    REQUIRE(rad::fleet::parse(text, path, &fc) == RAD_OK && fc.models.size() == 1);
    rad::fleet::resolve_beside(path, &fc);
    auto& c = fc.models.front().cfg;
    c.radiance_home = "C:/fixture/build/radiance_home";
    c.api_key = "fixture";
    c.api_key_env = "RED_W5_LOCAL_KEY";
    c.given["--radiance-home"] = "environment (RADIANCE_HOME)";
    c.given["--port"] = "environment (BRILLIANCE_SERVER_PORT)";
    c.given["--api-key-env"] = "environment (BRILLIANCE_SERVER_API_KEY)";
    REQUIRE(guard::parsed(fc, c.port));
    c.mm_max_patches = -1;
    REQUIRE(!guard::parsed(fc, c.port));
    c.mm_max_patches = 0;
    c.host_pool_mib = 20480;
    REQUIRE(!guard::parsed(fc, c.port));
    c.host_pool_mib = 2560;
    c.expert_ram_mib = 12288;
    REQUIRE(!guard::parsed(fc, c.port));
    c.expert_ram_mib = 256;
    c.given.erase("--mm-max-patches");
    REQUIRE(!guard::parsed(fc, c.port));
}

TEST(ppc_profiles_guarded_map_matches_path_parser_across_readers) {
    const auto root = std::filesystem::absolute("ppc-fixtures").lexically_normal().string();
    for (const bool ernie : {true, false}) {
        const auto& rule = ernie ? profiles::detail::ernie : profiles::detail::glm;
        const auto path = root + "\\red\\../" + rule.expert;
        std::vector<RadFileProfile> expected, rows;
        int32_t trunk = -1, actual = -1;
        REQUIRE(rad::xs_profile_load(root + "\\" + rule.expert, &expected, &trunk) == RAD_OK);
        REQUIRE(expected.size() == (ernie ? 20734u : 12089u));
        REQUIRE(trunk == (ernie ? 43 : 45));

        profiles::ExpertMap maps[4];
        brl::brt::ppc_launch::Digest first{};
        for (auto& map : maps) {
            REQUIRE(map.load(rule.family, root, path, rows, actual));
            REQUIRE(actual == trunk && rows.size() == expected.size());
            bool identical = true;
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& a = rows[i];
                const auto& b = expected[i];
                identical &= a.layer == b.layer && a.expert == b.expert && a.share == b.share;
            }
            CHECK(identical);
            brl::brt::ppc_launch::Digest id{};
            REQUIRE(map.identity(id));
            if (&map == maps) first = id;
            CHECK(id == first);
        }
        for (auto& map : maps) {
            const auto result = map.finish();
            CHECK(result.intact && result.released);
            CHECK(!map.finish().released);
            CHECK(!map.identity(first));
        }
    }
}

TEST(ppc_profiles_guarded_map_refuses_replacement_and_wrong_identity) {
    const auto root = std::filesystem::absolute(radtest::make_tmp_dir("expert")).lexically_normal().string();
    const auto& rule = profiles::detail::ernie;
    const auto path = root + "\\red\\../" + rule.expert;
    const auto local = root + "\\" + rule.expert;
    std::string bytes;
    brl::brt::ppc_launch::Digest sha{};
    REQUIRE(read_fixture(std::string("ppc-fixtures/") + rule.expert, bytes, sha));
    const auto write = [&] {
        std::ofstream out(local, std::ios::binary);
        out << bytes;
        out.close();
        return out.good();
    };
    std::vector<RadFileProfile> rows;
    int32_t trunk = 0;
    const auto reject = [&](Family family, const std::string& name) {
        profiles::ExpertMap map;
        rows.resize(1);
        REQUIRE(!map.load(family, root, name, rows, trunk));
        CHECK(rows.empty() && trunk == -1);
        CHECK(!map.identity(sha));
        const auto result = map.finish();
        CHECK(!result.intact && result.released);
    };
    REQUIRE(write());
    reject(Family::Unsupported, path);
    reject(Family::Glm53FlashMtp, path);
    reject(rule.family, local);
    reject(rule.family, path + std::string("\0suffix", 7));
    {
        profiles::ExpertMap map;
        REQUIRE(map.load(rule.family, root, path, rows, trunk));
        HANDLE writer = CreateFileW(std::filesystem::path(local).c_str(), GENERIC_WRITE,
                                    FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        const auto error = GetLastError();
        if (writer != INVALID_HANDLE_VALUE) CloseHandle(writer);
        CHECK(writer == INVALID_HANDLE_VALUE && error == ERROR_SHARING_VIOLATION);
        CHECK(!map.load(rule.family, root, path, rows, trunk));
        const auto result = map.finish();
        CHECK(!result.intact && result.released);
    }
    bytes[bytes.size() / 2] ^= 1;
    REQUIRE(write());
    reject(rule.family, path);
    bytes.pop_back();
    REQUIRE(write());
    reject(rule.family, path);
}

TEST(ppc_profiles_parser_and_bound_separation) {
    for (const bool ernie : {true, false}) {
        Fixture x;
        REQUIRE(parse_fixture(ernie, x));
        const auto& c = x.fleet.models.front().cfg;
        CHECK(x.result() == (ernie ? Family::Ernie55Iq3rsDspark : Family::Glm53FlashMtp));
        CHECK(c.host_pool_mib == (ernie ? 5120 : 14336));
        CHECK(c.ngram_placement == rad::TablePlacement::Auto);
        CHECK(!brl::brt::ppc_rank::eligible(c));
        brl::brt::ppc_launch::Digest digest{};
        CHECK(!brl::brt::ppc_identity::detail::settings(x.fleet, {}, digest));
    }
}

TEST(ppc_profiles_cross_family_and_identity) {
    Fixture e, g;
    REQUIRE(parse_fixture(true, e));
    REQUIRE(parse_fixture(false, g));
    REQUIRE(e.result() == Family::Ernie55Iq3rsDspark);
    REQUIRE(g.result() == Family::Glm53FlashMtp);
    CHECK(profiles::classify(e.fleet, g.inputs) == Family::Unsupported);
    CHECK(profiles::classify(g.fleet, e.inputs) == Family::Unsupported);
    for (const auto* base : {&e, &g}) {
        const auto& other = base == &e ? g : e;
        const auto& peer = other.fleet.models.front().cfg;
        const auto reject = [&](auto change) {
            Fixture x = *base;
            change(x.inputs, x.fleet.models.front().cfg);
            CHECK(x.result() == Family::Unsupported);
        };
        reject([](auto& i, auto&) { i.profile_sha[31] ^= 1; });
        reject([](auto& i, auto&) { i.expert_sha[0] ^= 1; });
        reject([](auto& i, auto&) { --i.model.bytes; });
        reject([](auto& i, auto&) { ++i.model.file_id; });
        reject([](auto& i, auto&) { ++i.model.mtime_ns; });
        reject([](auto& i, auto&) { ++i.expert_bytes; });
        reject([](auto& i, auto&) { i.external_template = profiles::RecordedFile{}; });
        reject([&](auto& i, auto&) { i.external_template = other.inputs.external_template; });
        reject([](auto& i, auto&) { i.profiles_root.clear(); });
        reject([](auto& i, auto&) { i.build_root += "\\.."; });
        reject([&](auto&, auto& c) { c.model = peer.model; });
        reject([](auto&, auto& c) { c.model[0] = 'C'; });
        reject([](auto&, auto& c) { c.model.append("\0other", 6); });
        reject([&](auto&, auto& c) { c.expert_profile = peer.expert_profile; });
        reject([](auto&, auto& c) { c.expert_profile = "../" + c.expert_profile; });
        reject([&](auto&, auto& c) { c.override_chat_template = peer.override_chat_template; });
        reject([&](auto&, auto& c) { c.radiance_home = peer.radiance_home; });
        reject([](auto&, auto& c) { c.radiance_home += ";C:\\extra"; });
        reject([&](auto&, auto& c) { c.kernel_hierarchy = peer.kernel_hierarchy; });
        reject([](auto&, auto& c) { std::swap(c.kernel_hierarchy[0], c.kernel_hierarchy[1]); });
        reject([](auto&, auto& c) { c.kernel_hierarchy.push_back("libgeneric"); });
        reject([](auto&, auto& c) { c.kernel_hierarchy = {"libr4d", "libref"}; });
        reject([](auto&, auto& c) { c.plugin_options.try_emplace("foreign"); });
    }
}

TEST(ppc_profiles_parsed_mutations) {
    for (const bool ernie : {true, false}) {
        Fixture base;
        REQUIRE(parse_fixture(ernie, base));
        REQUIRE(base.result() != Family::Unsupported);
        const auto reject = [&](auto change) {
            auto x = base;
            change(x.fleet);
            CHECK(x.result() == Family::Unsupported);
        };
        reject([](auto& f) { f.models.clear(); });
        reject([](auto& f) { f.models.emplace_back(); });
        reject([](auto& f) { f.virtuals.emplace_back(); });
        reject([](auto& f) { f.card_headroom_mib[3] = 960; });
        reject([](auto& f) { f.models.front().preload = rad::fleet::ModelEntry::Preload::No; });
        reject([](auto& f) { f.models.front().name = "deepseek41"; });
        reject([](auto& f) { f.path += ".bak"; });
        reject([](auto& f) { ++f.load_timeout_ms; });
        reject([](auto& f) { f.models.front().args.back() = "on"; });
        reject([](auto& f) { f.models.front().args.push_back("--plan-only"); });
        const auto config = [&](auto change) {
            reject([&](auto& f) { change(f.models.front().cfg); });
        };
        config([](auto& c) { c.given["--model"] = "environment (BRILLIANCE_MODEL_PATH)"; });
        config([](auto& c) { c.given.erase("--ppc-pin-limit-gib"); });
        config([](auto& c) { c.ppc_rank = 0; });
        config([](auto& c) { c.process_per_card = false; });
        config([](auto& c) { c.tp = 2; });
        config([](auto& c) { c.devices = {0}; });
        config([](auto& c) { c.tp_wire_exact = 0; });
        config([](auto& c) { c.p2p = rad::RAD_P2P_AUTO; });
        config([](auto& c) { c.deterministic = false; });
        config([](auto& c) { c.ppc_pin_limit_gib = 99; });
        config([](auto& c) { --c.gpu_headroom_mib; });
        config([](auto& c) { c.host_pool_mib *= 4; });
        config([](auto& c) { c.weights_disk_tier = true; });
        config([](auto& c) { c.expert_ram_mib = 1; });
        config([](auto& c) { c.expert_split = "128,128,128,128"; });
        config([](auto& c) { c.weight_prefetch = true; });
        config([](auto& c) { c.ngram_placement = rad::TablePlacement::Disk; });
        config([](auto& c) { c.ngram_resolved = rad::TablePlacement::Ram; });
        config([](auto& c) { c.debug_graph = true; });
        config([](auto& c) { c.plan_only = true; });
        config([](auto& c) { c.kv_resident = 1; });
        config([](auto& c) { c.kv_streams = true; });
        config([](auto& c) { c.prefix_cache_mib = 1; });
        config([](auto& c) { c.lora.max_loras = 1; });
        config([](auto& c) { c.lora.dir = "adapters"; });
        config([](auto& c) { c.max_seqs = 2; });
        config([](auto& c) { --c.max_tok; });
        config([](auto& c) { --c.max_ctx; });
        config([](auto& c) { c.prefill_stage_static = !c.prefill_stage_static; });
        config([](auto& c) { c.shard_trunk = -1; });
        config([](auto& c) { c.shard_attn = -1; });
        config([](auto& c) { c.kv_cache_dtype = "i4r"; });
        config([](auto& c) { ++c.mm_max_patches; });
        config([](auto& c) { c.n_spec = 0; });
        config([&](auto& c) { c.n_spec = ernie ? 2 : 7; });
        config([&](auto& c) { c.draft_window = ernie ? rad::DraftWindow::Fixed : rad::DraftWindow::Adaptive; });
        config([](auto& c) { c.draft_coupling = true; });
        config([](auto& c) { c.draft_verify_traversal = true; });
        config([](auto& c) { c.draft_depth_adaptive = true; });
        config([](auto& c) { ++c.draft_probe; });
        config([](auto& c) { c.draft_suffix = true; });
        config([](auto& c) { c.spec_ngram = 1; });
        config([](auto& c) { c.pipe_remote_drafter = true; });
        config([](auto& c) { c.draft_model = "other.rad"; });
        config([](auto& c) { c.weight_sidecar = "other.rad"; });
        config([](auto& c) { c.prefill_model = "other"; });
    }
}
}  // namespace

RAD_TEST_MAIN()
