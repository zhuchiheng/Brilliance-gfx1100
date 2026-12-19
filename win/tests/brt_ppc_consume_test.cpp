/* Synthetic reader boundaries only. No protected profile, loader or device. */
#if defined(_WIN32)
#include "rad_test.h"
#include "brt/ppc_consume_win32.h"
#include <filesystem>
#include <fstream>

namespace {
namespace consume = brl::brt::ppc_consume::detail;
namespace inputs = brl::brt::ppc_inputs;
using Source = inputs::Source;

rad::fleet::FleetConfig fixture() {
    rad::fleet::FleetConfig fleet;
    auto& c = fleet.models.emplace_back().cfg;
    c.process_per_card = true;
    c.tp = 4;
    c.expert_profile = "synthetic.json";
    c.served_model_name = "synthetic";
    c.host_pool_mib = 5120;
    c.n_spec = 7;
    return fleet;
}

TEST(ppc_consume_assign_keeps_protected_config_and_rejects_late_entry) {
    auto fleet = fixture();
    auto& original = fleet.models.front().cfg;
    for (int i = 0; i < 4; ++i) {
        const auto cfg = consume::assign(fleet, i);
        REQUIRE(cfg.has_value());
        CHECK(cfg->ppc_rank == i && original.ppc_rank == -1);
        CHECK(cfg->n_spec == 7 && cfg->host_pool_mib == 5120 && cfg->devices.empty());
    }
    CHECK(!consume::assign(fleet, -1));
    CHECK(!consume::assign(fleet, 4));
    original.devices = {0};
    CHECK(!consume::assign(fleet, 0));
    original.devices.clear();
    original.ppc_rank = 1;
    CHECK(!consume::assign(fleet, 1));
    original.ppc_rank = -1;
    original.weight_sidecar = "unprotected";
    CHECK(!consume::assign(fleet, 1));
    original.weight_sidecar.clear();
    original.draft_model = "unprotected";
    CHECK(!consume::assign(fleet, 1));
    original.draft_model.clear();
    original.rope_scaling = "none";
    CHECK(!consume::assign(fleet, 1));
    original.rope_scaling.clear();
    fleet.models.emplace_back();
    CHECK(!consume::assign(fleet, 1));
}

TEST(ppc_consume_template_requires_the_actual_decoder_source) {
    auto fleet = fixture();
    auto& c = fleet.models.front().cfg;
    rad::RadFile file;
    rad::VocabBuild vb;
    const inputs::Reader embedded{fleet, file, {}, 45, Source::Vocabulary, "a\r\nb\r\n"};
    CHECK(consume::apply_chat(embedded, c, vb) == Source::Missing);
    vb.chat_template = "a\nb";
    CHECK(consume::apply_chat(embedded, c, vb) == Source::Missing);
    vb.chat_template = embedded.raw_chat;
    CHECK(consume::apply_chat(embedded, c, vb) == Source::Vocabulary);
    CHECK(vb.chat_template == "a\r\nb\r\n");
    const inputs::Reader external{fleet, file, {}, 43, Source::External, "a\r\nb\r\n"};
    c.override_chat_template = "fixture.jinja";
    CHECK(consume::apply_chat(embedded, c, vb) == Source::Missing);
    CHECK(consume::apply_chat(external, c, vb) == Source::Missing);
    vb.chat_template.clear();
    auto other = c;
    other.override_chat_template = "other.jinja";
    CHECK(consume::apply_chat(external, other, vb) == Source::Missing);
    REQUIRE(consume::apply_chat(external, c, vb) == Source::External);
    vb.tokens.emplace_back("x");
    rad::Vocab loaded;
    REQUIRE(loaded.load(std::move(vb)) == RAD_OK);
    CHECK(loaded.chat_template() == "a\nb");
}

TEST(ppc_consume_observation_borrows_engine_outputs_and_exact_mapping) {
    radtest::TempDir dir("consume", false, true);
    auto fleet = fixture();
    auto& parsed = fleet.models.front().cfg;
    parsed.model = std::filesystem::absolute(dir.path + "/tables.bin").lexically_normal().string();
    // An empty quant at offset zero is a real string. An absent pointer fails.
    constexpr char pool[] = "\0synthetic\0chat\0x";
    constexpr rad_stroff chat = sizeof("\0synthetic");
    constexpr rad_stroff token = sizeof("\0synthetic\0chat");
    RadVocabHeader vh{};
    vh.n_tokens = 1;
    vh.kind = RAD_TOK_BPE;
    vh.bos = vh.eos = vh.eot = vh.pad_id = vh.unk = vh.sep = -1;
    vh.chat_template = chat;
    RadFileHeader h{};
    h.magic = RAD_MAGIC;
    h.version = RAD_FORMAT_VER;
    h.vocab_off = sizeof h;
    vh.tok_text_off = h.vocab_off + sizeof vh;
    h.vocab_bytes = sizeof vh + sizeof token;
    h.str_off = h.vocab_off + h.vocab_bytes;
    h.str_bytes = sizeof pool;
    h.file_bytes = h.str_off + sizeof pool;
    h.arch_id = 1;
    std::ofstream os(parsed.model, std::ios::binary);
    os.write(reinterpret_cast<const char*>(&h), sizeof h);
    os.write(reinterpret_cast<const char*>(&vh), sizeof vh);
    os.write(reinterpret_cast<const char*>(&token), sizeof token);
    os.write(pool, sizeof pool);
    os.close();
    REQUIRE(os.good());
    rad::RadFile file, other;
    REQUIRE(file.open(parsed.model.c_str()) == RAD_OK);
    REQUIRE(other.open(parsed.model.c_str()) == RAD_OK);
    const std::vector<RadFileProfile> rows{{3, 1, 1.f, 0.f}};
    const inputs::Reader r{fleet, file, rows, 45, Source::Vocabulary, "chat"};
    const auto cfg = consume::assign(fleet, 3);
    REQUIRE(cfg.has_value());
    std::vector<RadFileProfile> actual;
    CHECK(!consume::copy_rows(r, *cfg, (int64_t{1} << 32) + 45, actual));
    CHECK(!consume::copy_rows(r, *cfg, 44, actual));
    REQUIRE(consume::copy_rows(r, *cfg, 45, actual));
    CHECK(!consume::copy_rows(r, *cfg, 45, actual));
    RadModelMeta meta{};
    meta.n_layers = 45;
    meta.arch_id = file.str(file.header().arch_id);
    meta.quant = file.str(file.header().quant);
    rad::VocabBuild vb;
    REQUIRE(file.vocab().h != nullptr);
    REQUIRE(rad::vocab_deserialize(file.base(), static_cast<uint64_t>(file.size()),
                                   file.vocab().h, vb) == RAD_OK);
    REQUIRE(vb.tokens.size() == 1 && vb.tokens[0] == "x");
    CHECK(!consume::tables_match(file, meta, actual)); // no expert directory in this fixture
    const auto source = consume::apply_chat(r, *cfg, vb);
    rad::Vocab v;
    REQUIRE(v.load(std::move(vb)) == RAD_OK);
    const auto observe = [&] {
        return consume::observe(r, *cfg, file, meta, actual, source, v);
    };
    {
        const auto use = observe();
        REQUIRE(use.has_value());
        CHECK(&use->config == &*cfg && &use->file == &file);
        CHECK(use->arch.data() == meta.arch_id && use->quant && use->quant->empty());
        CHECK(use->rows.data() == actual.data() && use->rows.data() != rows.data());
        CHECK(use->effective_chat.data() == v.chat_template().data());
        inputs::Owner unbound;
        inputs::RankEvidence evidence;
        CHECK(!unbound.rank_evidence(*use, {}, evidence));
        CHECK(evidence.rank == -1);
        CHECK(!unbound.finish().intact);
    }
    CHECK(!consume::observe(r, *cfg, file, meta, rows, source, v));
    CHECK(!consume::observe(r, *cfg, other, meta, actual, source, v));
    CHECK(!consume::observe(r, *cfg, file, meta, actual, Source::External, v));
    rad::Vocab wrong;
    rad::VocabBuild different;
    different.tokens.emplace_back("x");
    different.chat_template = "different";
    REQUIRE(wrong.load(std::move(different)) == RAD_OK);
    CHECK(!consume::observe(r, *cfg, file, meta, actual, source, wrong));
    meta.quant = nullptr;
    CHECK(!observe());
    meta.quant = other.str(other.header().quant);
    CHECK(!observe());
    meta.quant = file.str(file.header().quant);
    actual.front().share = 0.5f;
    CHECK(!observe());
    actual.front().share = 1.f;
    CHECK(observe().has_value());
    file.close();
    CHECK(!observe());
}
}  // namespace
RAD_TEST_MAIN()
#endif
