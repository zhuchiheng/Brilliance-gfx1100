/* W6 private PPC inputs. One supervisor or one rank per owner. Serial startup
 * and evidence, no admission. Drain all borrows before checked finish(). */
#pragma once

#if defined(_WIN32)
#include "brt/ppc_expert_win32.h"
#include "format/radfile.h"

#include <cstring>
#include <span>

namespace brl::brt::ppc_inputs {
using ppc_launch::Digest;
using ppc_profiles::Family;
using Rows = std::span<const RadFileProfile>;

enum class Source { Missing, External, Vocabulary };

struct Tables {
    Digest header{}, directory{}, metadata{}, strings{};
    bool operator==(const Tables&) const = default;
};

// Local observations. Only the versioned binding is intended for agreement.
// Do not serialize native objects, pointers or structure padding.
struct Evidence {
    Family family = Family::Unsupported;
    Source source = Source::Missing;
    std::string arch;
    std::optional<std::string> quant;
    Tables tables;
    Digest profile{}, expert{}, expert_identity{}, chat{}, binding{};
    int32_t trunk = -1;
    size_t rows{};
    bool operator==(const Evidence&) const = default;
};

// Distinct from the common, pre-consumption input identity.
struct RankEvidence {
    int rank = -1;
    Evidence inputs;
};

namespace detail {
namespace id = ppc_identity::detail;
namespace profile = ppc_profiles::detail;
using id::Sha;
using id::Stamp;
using std::uint64_t;

// directory135 metadata pins. Only Owner chooses the production layout.
struct Layout {
    const profile::Rule& rule;
    const char *arch, *header, *directory, *metadata, *strings, *chat;
    uint64_t chat_bytes;
    int32_t trunk, first, experts, used;
    size_t rows;
};

inline constexpr Layout ernie{
    profile::ernie, "ernie55",
    "d0b608a21b07861d05f599376e8d64cf9292dd1c38614ae06893d10504c5412b",
    "f355e3c659b6d66bcf562950c7ebafc12e7c7d0c01628ba427232583e5bed487",
    "96fd8417db6d2e8289ee513ee4e1fce5c19728d72fb1e58ad5825abe21ffcc12",
    "4f7e82b391915983fe99d057c2af476a218591670d7243f9998f3e64b792612c",
    "230783d33a227b55ce7f5d15bfc1e620ebe0070cc61d981465ea21b7c9e1e186",
    3114, 43, 1, 512, 10, 20734
};
inline constexpr Layout glm{
    profile::glm, "glm5next",
    "e99c2c8885f3badf04b47a6a339491a76a8fdf67e46dc3bc3974b305f0de1ee6",
    "5427cf5f997fb0aa5bdb34e1c65c5d2a840d0dc93ef59d0ca686195609a37dfd",
    "c8760542cc7627d534240b53a4c542ee43ad431f90511c01d71500c1244dccf4",
    "306fcd07a798396cc8b048b989faa84c7011cf097b5832a720f24abf78e9b551",
    "a7dbce598b5afb3701299a528beeceab0353be8c98c7c5f7a9912addd831377c",
    10829, 45, 3, 288, 8, 12089
};

inline bool hash(const void* data, size_t bytes, Digest& out) noexcept {
    out = {};
    Sha h;
    return data && bytes && h.raw(data, bytes) && h.finish(out);
}

// bind117's st_ino and Unix nanoseconds are supplemental to the full stamp.
// Do not truncate a 128-bit ID, or round/overflow a FILETIME.
inline bool recorded(const Stamp& s, ppc_profiles::RecordedFile& out) noexcept {
    out = {};
    constexpr uint64_t epoch = 116444736000000000ull;
    uint64_t lo{}, hi{};
    std::memcpy(&lo, s.id.data(), 8);
    std::memcpy(&hi, s.id.data() + 8, 8);
    const auto ticks = static_cast<uint64_t>(s.written);
    if (!s.valid() || s.links != 1 || hi || !lo || ticks <= epoch ||
        ticks - epoch > UINT64_MAX / 100) return false;
    out = {static_cast<uint64_t>(s.bytes), (ticks - epoch) * 100, lo};
    return true;
}

// Keep a protected handle. Each byte read and subsequent name resolution uses
// a fresh handle checked against it. No allocation while holding that borrow.
class Locked final {
    card_file::WindowsOwner guard_;
    std::wstring name_;
    Stamp stamp_{};
    bool close_ok_ = true, finished_ = false;

    bool sample(bool first, std::string* bytes) noexcept {
        if (finished_ || name_.empty()) return guard_.refuse();
        const id::Native os;
        HANDLE h = os.open(name_.c_str());
        if (!os.valid(h)) return guard_.refuse();
        Stamp now{};
        const auto matches = [&] { return guard_.check(card_file::Reader::Main, h); };
        bool ok = matches() && os.read(h, now) && now.valid() && now.links == 1 &&
                  (first || now == stamp_) && guard_.check_size(now.bytes);
        if (ok && bytes) {
            DWORD got{};
            ok = bytes->size() == static_cast<uint64_t>(now.bytes) &&
                 ReadFile(h, bytes->data(), static_cast<DWORD>(bytes->size()), &got, nullptr) &&
                 got == bytes->size();
        }
        ok = ok && matches();
        if (!os.close(h)) close_ok_ = false;
        if (!ok || !close_ok_) return guard_.refuse();
        if (first) stamp_ = now;
        return true;
    }

public:
    bool acquire(const std::string& path) {
        name_ = id::path(path);
        return guard_.acquire(name_) && sample(true, nullptr);
    }
    bool text(std::string& bytes, Digest& digest) {
        bytes.clear();
        digest = {};
        if (stamp_.bytes <= 0 || static_cast<uint64_t>(stamp_.bytes) > id::kText)
            return guard_.refuse();
        bytes.resize(static_cast<size_t>(stamp_.bytes));
        if (sample(false, &bytes) && hash(bytes.data(), bytes.size(), digest)) return true;
        bytes.clear();
        return guard_.refuse();
    }
    bool stable() noexcept { return sample(false, nullptr); }
    const Stamp& stamp() const noexcept { return stamp_; }
    bool check(card_file::Reader who, HANDLE reader, int64_t bytes) noexcept {
        return guard_.check(who, reader) && guard_.check_size(bytes);
    }
    // Same field order as ExpertMap::identity. Join the classifier's own
    // observed JSON bytes to the second protected handle that parsed them.
    void write(Sha& h) const noexcept {
        h.wide(name_);
        h.wide(stamp_.volume.data());
        h.number(stamp_.serial);
        h.field(stamp_.id.data(), stamp_.id.size());
        h.number(stamp_.bytes);
        h.number(stamp_.created);
        h.number(stamp_.written);
        h.number(stamp_.changed);
        h.number(stamp_.attributes);
        h.number(stamp_.links);
    }
    [[nodiscard]] card_file::Finish finish() noexcept {
        if (finished_) return {};
        if (stamp_.valid() && !stable()) guard_.refuse();
        finished_ = true;
        const auto result = guard_.finish();
        return {close_ok_ && result.intact, close_ok_ && result.released};
    }
};

static_assert(sizeof(RadFileHeader) == 248 && sizeof(RadFileEntry) == 136 &&
              sizeof(RadFileKV) == 24 && sizeof(RadFileProfile) == 16 && sizeof(size_t) == 8);

// Bound all arithmetic before touching a table. Appended tables may follow
// the pool. Never hash padding, planes or the payload as part of these pins.
inline bool tables(std::span<const uint8_t> view, Tables& out) noexcept {
    out = {};
    RadFileHeader h{};
    if (view.size() < sizeof h) return false;
    std::memcpy(&h, view.data(), sizeof h);
    if (h.magic != RAD_MAGIC || h.version != RAD_FORMAT_VER || h.file_bytes != view.size() ||
        h.data_off < sizeof h || h.data_off > view.size() || !h.data_bytes ||
        h.data_bytes > view.size() - h.data_off) return false;
    auto section = [&](uint64_t off, uint64_t count, size_t width, Digest& d) {
        if (off < sizeof h || off > view.size() || !count ||
            count > (64ull << 20) / width || count > (view.size() - off) / width) return false;
        const auto bytes = count * width;
        return (off + bytes <= h.data_off || off >= h.data_off + h.data_bytes) &&
               hash(view.data() + off, bytes, d);
    };
    Tables result;
    if (!hash(view.data(), sizeof h, result.header) ||
        !section(h.dir_off, h.dir_count, sizeof(RadFileEntry), result.directory) ||
        !section(h.meta_off, h.meta_count, sizeof(RadFileKV), result.metadata) ||
        !section(h.str_off, h.str_bytes, 1, result.strings)) return false;
    out = result;
    return true;
}

inline bool pinned(const Layout& l, const Tables& t) {
    return profile::digest(t.header, l.header) && profile::digest(t.directory, l.directory) &&
           profile::digest(t.metadata, l.metadata) && profile::digest(t.strings, l.strings);
}

inline bool template_bytes(const Layout& l, std::string_view embedded,
                           std::optional<std::string_view> external, Evidence& e) {
    e.source = Source::Missing;
    e.chat = {};
    const bool override_file = l.rule.external_template.has_value();
    if (external.has_value() != override_file || embedded.empty() != override_file) return false;
    const auto raw = external.value_or(embedded);
    Digest d{};
    if (raw.size() != l.chat_bytes || raw.find('\0') != raw.npos ||
        raw.find('\x1a') != raw.npos || !hash(raw.data(), raw.size(), d) ||
        !profile::digest(d, l.chat)) return false;
    e.chat = d;
    e.source = override_file ? Source::External : Source::Vocabulary;
    return true;
}

// Preserve load_vocab semantics. GLM's in-container string stays byte-exact.
inline std::string effective(Source source, std::string_view raw) {
    if (source == Source::Vocabulary) return std::string(raw);
    std::string out;
    if (source != Source::External) return out;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\r' && i + 1 < raw.size() && raw[i + 1] == '\n') continue;
        out.push_back(raw[i]);
    }
    while (!out.empty() && (out.back() == '\r' || out.back() == '\n')) out.pop_back();
    if (out.find_first_not_of(" \t\r\n") == out.npos) out.clear();
    return out;
}

inline bool rows_valid(const Layout& l, int32_t trunk, Rows rows) noexcept {
    if (trunk != l.trunk || rows.size() != l.rows || rows.empty()) return false;
    int32_t layer = -1, expert = -1;
    for (const auto& r : rows) {
        if (r.layer < l.first || r.layer >= trunk || r.expert < 0 || r.expert >= l.experts ||
            r.layer < layer || (r.layer == layer && r.expert <= expert) ||
            !(r.share > 0 && r.share <= 1) || r.reserved != 0) return false;
        layer = r.layer;
        expert = r.expert;
    }
    return true;
}

inline bool same_rows(Rows a, Rows b) noexcept {
    if (a.empty() || a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].layer != b[i].layer || a[i].expert != b[i].expert ||
            a[i].share != b[i].share || a[i].reserved != b[i].reserved) return false;
    return true;
}
}  // namespace detail

// All views expire at finish. The rank reads these bytes and rows instead of
// reopening paths. It must compare the outputs at the point of consumption.
struct Reader {
    const rad::fleet::FleetConfig& fleet;
    const rad::RadFile& file;
    Rows rows;
    int32_t trunk;
    Source source;
    std::string_view raw_chat;
    std::string effective_chat() const { return detail::effective(source, raw_chat); }
};

struct RankUse {
    const rad::Config& config;
    const rad::RadFile& file;
    std::string_view arch;
    std::optional<std::string_view> quant;
    Rows rows;
    int32_t trunk;
    Source source;
    std::string_view effective_chat;
};

namespace detail {
inline bool consumed(int rank, const Reader& r, const RankUse& use,
                     const Evidence& e, const Digest& supervisor) {
    if (rank < 0 || rank >= 4 || use.config.ppc_rank != rank || use.config.tp != 4 ||
        !use.config.process_per_card || r.fleet.models.size() != 1 ||
        &use.file != &r.file || !r.file.is_open() || supervisor == Digest{} ||
        supervisor != e.binding || e.arch.empty() || e.arch != use.arch ||
        !e.quant || !use.quant || *e.quant != *use.quant || e.source == Source::Missing ||
        use.source != e.source || r.source != e.source || e.trunk <= 0 ||
        use.trunk != e.trunk || r.trunk != e.trunk || r.rows.size() != e.rows ||
        !same_rows(r.rows, use.rows) || use.effective_chat.empty() ||
        r.effective_chat() != use.effective_chat) return false;
    const auto& c = r.fleet.models.front().cfg;
    return c.model == use.config.model && c.expert_profile == use.config.expert_profile &&
           c.override_chat_template == use.config.override_chat_template &&
           c.served_model_name == use.config.served_model_name;
}
}  // namespace detail

class Owner final {
    enum class Phase { Empty, Opening, Held, Closed };
    Phase phase_ = Phase::Empty;
    int rank_ = -2;
    bool attempted_ = false, issued_ = false, witnessed_ = false;
    std::atomic<bool> failed_{false};
    const detail::Layout* layout_ = nullptr;
    ppc_profiles::Inputs inputs_;
    rad::fleet::FleetConfig fleet_;
    detail::Locked yaml_, model_, expert_, external_;
    ppc_profiles::ExpertMap map_;
    std::vector<RadFileProfile> rows_;
    int32_t trunk_ = -1;
    std::optional<std::string> external_bytes_;
    std::string chat_;
    Evidence initial_;
    card_file::MainReceipt receipt_;
    rad::RadFile file_;  // destroyed before the receipt and every guard

    static bool main_reader(void* raw, int fd, int64_t bytes) noexcept {
        const auto h = fd < 0 ? -1 : _get_osfhandle(fd);
        return raw && h != -1 && h != -2 &&
               static_cast<Owner*>(raw)->model_.check(card_file::Reader::Main,
                                                       reinterpret_cast<HANDLE>(h), bytes);
    }

    bool parse(const std::string& path) {
        const auto& rule = layout_->rule;
        std::string text;
        if (!yaml_.acquire(path) || !yaml_.text(text, inputs_.profile_sha) ||
            !detail::profile::digest(inputs_.profile_sha, rule.profile_sha) ||
            rad::fleet::parse(text, path, &fleet_) != RAD_OK || fleet_.models.size() != 1)
            return false;
        rad::fleet::resolve_beside(path, &fleet_);
        const auto& c = fleet_.models.front().cfg;
        // Reject path overrides before opening any path from the parser.
        if (c.model != rule.model || c.override_chat_template != rule.chat ||
            c.expert_profile != inputs_.profiles_root + "\\red\\../" + rule.expert ||
            !expert_.acquire(c.expert_profile) || !expert_.text(text, inputs_.expert_sha) ||
            !model_.acquire(c.model) || !detail::recorded(model_.stamp(), inputs_.model))
            return false;
        inputs_.expert_bytes = text.size();
        if (rule.external_template) {
            Digest d{};
            if (!external_.acquire(c.override_chat_template) ||
                !detail::recorded(external_.stamp(), inputs_.external_template.emplace()) ||
                !external_.text(external_bytes_.emplace(), d) ||
                !detail::profile::digest(d, layout_->chat)) return false;
        }
        const auto family = ppc_profiles::classify(fleet_, inputs_);
        return family == rule.family &&
               map_.load(family, inputs_.profiles_root, c.expert_profile, rows_, trunk_);
    }

    bool inspect(Evidence& e) {
        const auto& l = *layout_;
        if (!receipt_.ready() || !file_.is_open() || !file_.check_main(this, main_reader) ||
            file_.size() != model_.stamp().bytes || file_.path() != fleet_.models.front().cfg.model ||
            reinterpret_cast<const uint8_t*>(&file_.header()) != file_.base() ||
            !detail::tables({file_.base(), static_cast<size_t>(file_.size())}, e.tables) ||
            !detail::pinned(l, e.tables)) return false;
        const auto& h = file_.header();
        const auto vocab = file_.vocab();
        if (!vocab || h.vocab_bytes < sizeof(RadVocabHeader) || h.vocab_off > h.file_bytes ||
            h.vocab_bytes > h.file_bytes - h.vocab_off ||
            reinterpret_cast<const uint8_t*>(vocab.h) != file_.base() + h.vocab_off ||
            h.arch_id >= h.str_bytes || h.quant >= h.str_bytes ||
            vocab.h->chat_template >= h.str_bytes) return false;
        e.arch = file_.str(h.arch_id);
        e.quant = file_.str(h.quant);
        const std::string_view embedded(file_.str(vocab.h->chat_template));
        if (e.arch != l.arch || !e.quant->empty() ||
            !detail::template_bytes(l, embedded, external_bytes_, e)) return false;
        const auto raw = external_bytes_ ? std::string_view(*external_bytes_) : embedded;
        if (phase_ == Phase::Opening) chat_ = raw;
        if (chat_ != raw) return false;

        const auto meta = [&](const char* key, int64_t expected) {
            int64_t value = -1;
            return file_.get_i(key, &value) && value == expected;
        };
        if (!meta("n_layers", l.trunk) || !meta("n_expert", l.experts) ||
            !meta("n_expert_used", l.used) || !meta("n_expert_shared", 1) ||
            file_.group_count() != 46 - l.first || !detail::rows_valid(l, trunk_, rows_))
            return false;
        // Includes draft groups, which have no rows in these two trunk maps.
        for (int32_t i = 0; i < 46; ++i) {
            const auto* g = file_.group_for_layer(i);
            if (i < l.first) {
                if (g) return false;
            } else if (!g || g->layer != i || g->n_expert != l.experts || g->n_slot <= 0)
                return false;
        }
        e.trunk = trunk_;
        e.rows = rows_.size();
        return file_.check_main(this, main_reader) && receipt_.ready();
    }

    bool observe(Evidence& e) {
        e.family = ppc_profiles::classify(fleet_, inputs_);
        if (e.family != layout_->rule.family || !yaml_.stable() || !model_.stable() ||
            !expert_.stable() || (external_bytes_ && !external_.stable()) ||
            !map_.identity(e.expert_identity) || !inspect(e)) return false;
        e.profile = inputs_.profile_sha;
        e.expert = inputs_.expert_sha;
        detail::Sha parsed;
        parsed.text("brl.ppc.expert.v1");
        parsed.number(static_cast<uint64_t>(e.family));
        expert_.write(parsed);
        parsed.digest(e.expert);
        Digest expected{};
        if (!parsed.finish(expected) || expected != e.expert_identity) return false;

        detail::Sha h;
        h.text("brl.ppc.inputs.v1");
        h.number(static_cast<uint64_t>(e.family));
        h.text(inputs_.profiles_root);
        h.text(inputs_.build_root);
        yaml_.write(h);
        h.digest(e.profile);
        model_.write(h);
        h.digest(e.tables.header);
        h.digest(e.tables.directory);
        h.digest(e.tables.metadata);
        h.digest(e.tables.strings);
        h.text(e.arch);
        h.text(*e.quant);
        h.digest(e.expert_identity);
        h.number(e.trunk);
        h.number(e.rows);
        h.field(rows_.data(), rows_.size() * sizeof(RadFileProfile));
        h.number(static_cast<uint64_t>(e.source));
        if (external_bytes_) external_.write(h);
        h.number(file_.vocab().h->chat_template);
        h.digest(e.chat);
        return h.finish(e.binding);
    }

    bool retained() noexcept try {
        Evidence now;
        return phase_ == Phase::Held && !failed_ && observe(now) && now == initial_ && !failed_;
    } catch (...) {
        return refuse();
    }

    Reader view() const noexcept {
        return {fleet_, file_, rows_, trunk_, initial_.source, chat_};
    }

public:
    Owner() = default;
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;
    ~Owner() { if (phase_ != Phase::Closed) (void)finish(); }

    bool refuse() noexcept {
        failed_ = true;
        return false;
    }

    // -1 is the supervisor. Both sides independently parse the exact guarded
    // YAML with the real environment, before any per-rank configuration edits.
    [[nodiscard]] bool open(const std::string& path, const std::string& profiles_root,
                            const std::string& build_root, int rank) noexcept try {
        if (phase_ != Phase::Empty || failed_ || rank < -1 || rank >= 4 ||
            !detail::profile::root(profiles_root) || !detail::profile::root(build_root))
            return refuse();
        phase_ = Phase::Opening;
        rank_ = rank;
        inputs_.profiles_root = profiles_root;
        inputs_.build_root = build_root;
        const auto dir = profiles_root + "\\red\\";
        if (path == dir + detail::ernie.rule.yaml) layout_ = &detail::ernie;
        else if (path == dir + detail::glm.rule.yaml) layout_ = &detail::glm;
        else return refuse();
        if (!parse(path)) return refuse();
        attempted_ = true;
        if (file_.open_checked(layout_->rule.model, this, main_reader, &receipt_) != RAD_OK ||
            !observe(initial_)) return refuse();
        phase_ = Phase::Held;
        return true;
    } catch (...) {
        return refuse();
    }

    [[nodiscard]] std::optional<Reader> reader() noexcept {
        if (!retained()) { refuse(); return {}; }
        issued_ = true;
        return view();
    }

    // Only independent live, borrowed model handles may be checked concurrently.
    // An I/O, open, close or join failure must also call refuse().
    [[nodiscard]] bool check_reader(card_file::Reader who, HANDLE h, int64_t bytes) noexcept {
        if (phase_ != Phase::Held || failed_ || who == card_file::Reader::Main ||
            !model_.check(who, h, bytes)) return refuse();
        return !failed_;
    }

    // Pre-consumption identity for launch agreement. Does not witness rank use.
    [[nodiscard]] bool evidence(Evidence& out) noexcept try {
        out = {};
        if (!retained()) return refuse();
        out = initial_;
        return true;
    } catch (...) {
        out = {};
        return refuse();
    }

    [[nodiscard]] bool inspection_rank(int rank, const std::string& build,
                                        const std::string& homes) const noexcept {
        return phase_ == Phase::Held && !failed_ && rank >= 0 && rank < 4 && rank_ == rank &&
               build == inputs_.build_root && fleet_.models.size() == 1 &&
               fleet_.models.front().cfg.radiance_home == homes;
    }

    [[nodiscard]] bool rank_evidence(const RankUse& use, const Digest& supervisor,
                                     RankEvidence& out) noexcept try {
        if (!issued_ || !retained() ||
            !detail::consumed(rank_, view(), use, initial_, supervisor)) {
            out = {};
            return refuse();
        }
        // Recheck the actual config, reversing only the witnessed rank assignment.
        auto current = fleet_;
        current.models.front().cfg = use.config;
        current.models.front().cfg.ppc_rank = -1;
        if (ppc_profiles::classify(current, inputs_) != initial_.family) {
            out = {};
            return refuse();
        }
        out = {rank_, initial_};
        witnessed_ = true;
        return true;
    } catch (...) {
        out = {};
        return refuse();
    }

    // After the last consumer joins. Never short-circuit a close, retry a
    // suspect handle, or let a destructor's best effort stand in for proof.
    [[nodiscard]] card_file::Finish finish() noexcept {
        if (phase_ == Phase::Closed) return {};
        const bool retained_ok = retained();
        phase_ = Phase::Closed;
        file_.close();
        const bool mapping = receipt_.complete();
        const auto map = map_.finish();
        const auto expert = expert_.finish();
        const auto model = model_.finish();
        const auto yaml = yaml_.finish();
        const auto external = external_.finish();
        const bool released = (!attempted_ || mapping) && map.released && expert.released &&
                              model.released && yaml.released && external.released;
        const bool intact = retained_ok && !failed_ && mapping && (rank_ == -1 || witnessed_) &&
                            map.intact && expert.intact && model.intact && yaml.intact &&
                            (!external_bytes_ || external.intact);
        return {intact && released, released};
    }
};

}  // namespace brl::brt::ppc_inputs
#endif
