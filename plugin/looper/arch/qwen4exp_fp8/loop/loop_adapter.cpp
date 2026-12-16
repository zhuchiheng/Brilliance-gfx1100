/* loop_adapter.cpp -- see loop_adapter.h. */
#include "loop_adapter.h"

#include "rad_plugin.h"      /* rad_f32_to_bf16 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace loopq {

namespace {

/* ---------------------------------------------------------------- a small JSON reader
 * Enough for a safetensors header and the adapter's sidecar: objects, arrays, strings, numbers,
 * true / false / null. Values are kept as a tree; no escapes beyond the common ones are decoded
 * (tensor names are plain ASCII). */
struct JMember;
struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool   b = false;
    double num = 0;
    std::string str;
    std::vector<JVal> arr;
    /* std::vector of a still-incomplete type is allowed (C++17); std::pair<std::string, JVal> is
     * not, and clang + libstdc++ reject it (GitHub issue #1). Members keep the file's key order. */
    std::vector<JMember> obj;
    const JVal* find(const char* key) const;
};
struct JMember { std::string first; JVal second; };
inline const JVal* JVal::find(const char* key) const {
    for (const auto& kv : obj) if (kv.first == key) return &kv.second;
    return nullptr;
}

struct JParser {
    const char* p; const char* e;
    bool ok = true;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) ++p; }
    bool lit(const char* s) {
        const size_t n = std::strlen(s);
        if ((size_t)(e - p) >= n && std::memcmp(p, s, n) == 0) { p += n; return true; }
        return false;
    }
    std::string str() {
        std::string out;
        if (p >= e || *p != '"') { ok = false; return out; }
        ++p;
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) {
                ++p;
                switch (*p) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'u': out += '?'; p += (e - p > 4 ? 4 : e - p - 1); break;
                    default:  out += *p; break;
                }
                ++p;
            } else {
                out += *p++;
            }
        }
        if (p >= e) { ok = false; return out; }
        ++p;
        return out;
    }
    JVal val(int depth = 0) {
        JVal v;
        ws();
        if (p >= e || depth > 64) { ok = false; return v; }
        if (*p == '{') {
            ++p; v.kind = JVal::Obj; ws();
            if (p < e && *p == '}') { ++p; return v; }
            while (ok) {
                ws();
                std::string k = str();
                ws();
                if (p >= e || *p != ':') { ok = false; break; }
                ++p;
                v.obj.push_back(JMember{std::move(k), val(depth + 1)});
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; break; }
                ok = false;
            }
        } else if (*p == '[') {
            ++p; v.kind = JVal::Arr; ws();
            if (p < e && *p == ']') { ++p; return v; }
            while (ok) {
                v.arr.push_back(val(depth + 1));
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; break; }
                ok = false;
            }
        } else if (*p == '"') {
            v.kind = JVal::Str; v.str = str();
        } else if (lit("true")) {
            v.kind = JVal::Bool; v.b = true;
        } else if (lit("false")) {
            v.kind = JVal::Bool; v.b = false;
        } else if (lit("null")) {
            v.kind = JVal::Null;
        } else {
            char* end = nullptr;
            std::string tmp(p, (size_t)((e - p) < 64 ? (e - p) : 64));
            v.num = std::strtod(tmp.c_str(), &end);
            if (end == tmp.c_str()) { ok = false; return v; }
            p += end - tmp.c_str();
            v.kind = JVal::Num;
        }
        return v;
    }
};

bool read_file(const std::string& path, std::string* out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char buf[65536];
    size_t n;
    out->clear();
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out->append(buf, n);
    std::fclose(f);
    return true;
}

void cfg_from_json(const JVal& root, Config* c) {
    const JVal* lc = root.find("loop_config");
    if (!lc || lc->kind != JVal::Obj) lc = &root;
    auto num = [&](const char* k, double d) {
        const JVal* v = lc->find(k);
        return v && v->kind == JVal::Num ? v->num : d;
    };
    c->core_start  = (int)num("core_start", c->core_start);
    c->core_end    = (int)num("core_end", c->core_end);
    c->lora_rank   = (int)num("lora_rank", c->lora_rank);
    c->lora_alpha  = num("lora_alpha", c->lora_alpha);
    c->mixer_rank  = (int)num("mixer_rank", c->mixer_rank);
    c->entry_rank  = (int)num("entry_rank", c->entry_rank);
    c->coda_layers = (int)num("coda_lora_layers", c->coda_layers);
    c->cd_omega    = num("loop_cd_omega", c->cd_omega);
    /* A null t_max keeps the default (no cap). */
    c->t_max       = (int)num("t_max", c->t_max);
    if (const JVal* v = lc->find("per_pass_conditioning"); v && v->kind == JVal::Bool)
        c->per_pass = v->b;
    if (const JVal* v = lc->find("mode"); v && v->kind == JVal::Str) c->mode = v->str;
    if (const JVal* v = lc->find("delta_rms_match"); v && v->kind == JVal::Bool)
        c->rms_match = v->b;
    /* The blocks (docs/LOOP.md, Multi-block): the `blocks` list, each block's tensors under "blocks.{k}.", or
     * the one top-level core with no prefix. */
    c->blocks.clear();
    c->multi = false;
    if (const JVal* bl = lc->find("blocks"); bl && bl->kind == JVal::Arr) {
        c->multi = true;
        for (size_t k = 0; k < bl->arr.size(); ++k) {
            const JVal& e = bl->arr[k];
            BlockCfg b;
            b.prefix = "blocks." + std::to_string(k) + ".";
            b.name = "b" + std::to_string(k);
            if (e.kind == JVal::Obj) {
                auto bn = [&](const char* key, double d) {
                    const JVal* v = e.find(key);
                    return v && v->kind == JVal::Num ? v->num : d;
                };
                b.core_start = (int)bn("core_start", 0);
                b.core_end   = (int)bn("core_end", 0);
                b.passes     = (int)bn("passes", 0);
                if (const JVal* v = e.find("name"); v && v->kind == JVal::Str) b.name = v->str;
            }
            c->blocks.push_back(b);
        }
        if (!c->blocks.empty()) {
            c->core_start = c->blocks.front().core_start;
            c->core_end = c->blocks.back().core_end;
        }
    } else {
        BlockCfg b;
        b.core_start = c->core_start;
        b.core_end = c->core_end;
        c->blocks.push_back(b);
    }
    c->coda_start = (int)num("coda_start", c->blocks.empty() ? c->core_end : c->blocks.back().core_end);
}

std::mutex g_mu;
std::map<std::string, std::weak_ptr<const Adapter>> g_open;

/* The Looper guards (docs/LOOP.md lists G1-G10; here G1-G4, G8, G9's file part): each refuses a
 * sidecar the Looper would otherwise serve silently wrong. "" = accept. */
std::string sidecar_guards(const JVal& root, const JVal& lc, Config* c) {
    auto str_key = [&](const char* k, std::string* out) -> int {   /* 0 absent, 1 string, -1 other */
        const JVal* v = lc.find(k);
        if (!v) v = root.find(k);
        if (!v || v->kind == JVal::Null) return 0;
        if (v->kind != JVal::Str) return -1;
        *out = v->str;
        return 1;
    };
    /* G3: the math is stated. Absent `delta_rms_match` used to mean alesha; a v4 adapter that lost
     * the key would be served with alesha gates. RADIANCE_LOOP_V4 states it instead. */
    const char* v4env = std::getenv("RADIANCE_LOOP_V4");
    const bool v4set = v4env && *v4env;
    {
        const JVal* v = lc.find("delta_rms_match");
        const JVal* version = root.find("version");
        const JVal* stage = root.find("stage");
        /* Alesha's published Flash Next checkpoint predates this field. Its declared
         * training stage identifies the original, non-RMS-matched loop math. */
        const bool published_flash = !v && version && version->kind == JVal::Num &&
            version->num == 3 && stage && stage->str == "flash_stage2_rlvr" &&
            !c->multi && c->blocks.size() == 1 &&
            c->blocks.front().core_start == 16 && c->blocks.front().core_end == 32;
        if ((!v || v->kind != JVal::Bool) && !published_flash && !v4set)
            return "the sidecar has no boolean `delta_rms_match` (true: RMS matched, false: alesha); "
                   "set it, or RADIANCE_LOOP_V4=1/0 to state the math (G3)";
    }
    const bool v4 = v4set ? std::atoi(v4env) != 0 : c->rms_match;
    /* G1: every mixer reads the previous pass's core exit; upstream's default `layer_tap` (the
     * stream in front of layer i) loads cleanly and computes something else. */
    std::string s;
    int k = str_key("mixer_source", &s);
    if (k < 0) return "`mixer_source` is not a string (G1)";
    if (k > 0 && s != "core_exit")
        return "mixer_source `" + s + "`: the Looper implements only `core_exit` (every mixer reads "
               "the previous pass's core exit) (G1)";
    /* G2: the entry's s_hat must be the math's: v4 rms_match(gn(m), a), alesha gn(m) * rms(a). */
    k = str_key("s_hat_mode", &s);
    if (k < 0) return "`s_hat_mode` is not a string (G2)";
    if (k > 0) {
        const char* want = v4 ? "rms_match" : "mul_ref_rms";
        if (s != want)
            return "s_hat_mode `" + s + "` does not fit the " + (v4 ? "v4" : "alesha") +
                   " math, which computes `" + want + "` (G2)";
    }
    /* G4: the slot cap. Upstream writes top-level `T_max` and `loop_config.max_trained_passes`,
     * never `t_max`; read them when `t_max` is absent, refuse when the stated values disagree. */
    {
        struct Src { const char* name; const JVal* v; };
        const Src src[] = { { "t_max", lc.find("t_max") },
                            { "T_max", root.find("T_max") ? root.find("T_max") : lc.find("T_max") },
                            { "max_trained_passes", lc.find("max_trained_passes") } };
        int have = -2;            /* -2: none stated; -1: null (no cap); else the value */
        const char* first = nullptr;
        for (const Src& x : src) {
            if (!x.v) continue;
            int val;
            if (x.v->kind == JVal::Null) val = -1;
            else if (x.v->kind == JVal::Num) val = (int)x.v->num;
            else return std::string("`") + x.name + "` is not a number or null (G4)";
            if (have != -2 && val != have)
                return std::string("`") + first + "` and `" + x.name + "` disagree (" +
                       (have < 0 ? std::string("null") : std::to_string(have)) + " vs " +
                       (val < 0 ? std::string("null") : std::to_string(val)) + ") (G4)";
            if (have == -2) { have = val; first = x.name; }
        }
        if (!lc.find("t_max") && have >= 0) c->t_max = have;
    }
    /* G8: one LoRA rank. The per-module checks refuse another rank too, but at the first layer and
     * as "rank"/"shape"; the sidecar names the cause (upstream's --gate-lora-rank defaults to 8). */
    for (const char* rk : { "coda_lora_rank", "router_lora_rank", "coda_router_lora_rank" }) {
        const JVal* v = lc.find(rk);
        if (v && v->kind == JVal::Num && v->num > 0 && (int)v->num != c->lora_rank)
            return std::string("`") + rk + "` " + std::to_string((int)v->num) + " differs from `lora_rank` " +
                   std::to_string(c->lora_rank) + "; the Looper serves one rank (G8)";
    }
    if (const JVal* v = lc.find("router_lora_rank"); v && v->kind == JVal::Num && v->num > 0)
        c->router_required = true;
    return "";
}

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

/* G6, G7, G9 over the tensor names and shapes. "" = accept. */
std::string tensor_guards_impl(const Adapter& ad, const std::vector<std::string>& names) {
    auto shp = [&](const std::string& n) { return ad.get_unmarked(n).shape; };
    auto str = [](const std::vector<int64_t>& v) {
        std::string o = "[";
        for (size_t i = 0; i < v.size(); ++i) o += (i ? ", " : "") + std::to_string(v[i]);
        return o + "]";
    };
    /* G6 (LoRA gates): `<mod>.pass_delta` / `.rem_delta` come as a pair, each [S, r] with the
     * module's rank; ignoring a misshapen one meant gate 1 (not the trained adapter). */
    for (const std::string& n : names) {
        for (const char* suf : { ".pass_delta", ".rem_delta" }) {
            if (!ends_with(n, suf)) continue;
            const std::string base = n.substr(0, n.size() - std::strlen(suf));
            const std::string other = base + (std::strcmp(suf, ".pass_delta") == 0 ? ".rem_delta" : ".pass_delta");
            if (!ad.has(other)) return n + " has no " + other + " (G6)";
            if (!ad.has(base + ".lora_a")) return n + ": no " + base + ".lora_a beside it (G6)";
            const auto s = shp(n), o = shp(other), a = shp(base + ".lora_a");
            if (s.size() != 2 || o.size() != 2 || s[0] != o[0] || s[0] < 1 || a.size() != 2 ||
                s[1] != a[0] || o[1] != a[0])
                return n + " is " + str(s) + " and " + other + " " + str(o) + "; both must be [S, " +
                       (a.size() == 2 ? std::to_string(a[0]) : std::string("r")) + "] (G6)";
        }
    }
    /* G6 (slot vectors): `<base>` [D] with `<pass>` / `<rem>` [S, D] as a pair. */
    static const char* const kSlots[][3] = {
        { "g_state_base", "g_state_pass", "g_state_rem" }, { "g_mix_base", "g_mix_pass", "g_mix_rem" },
        { "gamma", "gamma_pass", "gamma_rem" }, { "delta_kappa", "dkappa_pass", "dkappa_rem" } };
    for (const std::string& n : names) {
        for (const auto& t : kSlots) {
            for (int w : { 1, 2 }) {
                const std::string suf = std::string(".") + t[w];
                if (!ends_with(n, suf)) continue;
                const std::string pf = n.substr(0, n.size() - suf.size() + 1);
                const std::string other = pf + t[3 - w], base = pf + t[0];
                if (!ad.has(other)) return n + " has no " + other + " (G6)";
                if (!ad.has(base)) return n + ": no " + base + " beside it (G6)";
                const auto s = shp(n), o = shp(other), b = shp(base);
                if (b.size() != 1 || s.size() != 2 || o.size() != 2 || s[0] != o[0] || s[0] < 1 ||
                    s[1] != b[0] || o[1] != b[0])
                    return n + " is " + str(s) + " and " + other + " " + str(o) + " beside " + base + " " +
                           str(b) + "; the slot terms must be [S, D] (G6)";
            }
        }
    }
    /* G7: the shared expert's gate and up LoRAs feed one fused gate_up site: both or neither. */
    for (const std::string& n : names) {
        for (const char* pr : { "mlp.shared_expert.gate_proj.lora_a", "mlp.shared_expert.up_proj.lora_a" }) {
            if (!ends_with(n, pr)) continue;
            const bool gate = std::strstr(pr, "gate_proj") != nullptr;
            const std::string pf = n.substr(0, n.size() - std::strlen(pr));
            const std::string other = pf + (gate ? "mlp.shared_expert.up_proj.lora_a"
                                                 : "mlp.shared_expert.gate_proj.lora_a");
            if (!ad.has(other)) return n + " has no " + other + "; the shared gate/up LoRAs come as a pair (G7)";
        }
    }
    /* G9 (file part): a trained router LoRA that the file does not carry (e.g. saved as
     * `mlp.gate.lora_proj.*`, which the Looper never looks up). */
    if (ad.cfg().router_required) {
        bool any = false;
        for (const std::string& n : names) any = any || ends_with(n, "mlp.gate.lora_a");
        if (!any)
            return "the sidecar's router_lora_rank says a router LoRA was trained, but no `mlp.gate.lora_a` "
                   "is in the file (G9)";
    }
    return "";
}
std::string tensor_guards(const Adapter& ad) { return tensor_guards_impl(ad, ad.names()); }

inline uint16_t bf(float f) { return rad_f32_to_bf16(f); }

}  /* namespace */

Adapter::~Adapter() {
    if (map_) munmap(map_, map_len_);
}

std::shared_ptr<const Adapter> Adapter::open(const std::string& st_path, std::string* err,
                                             bool cascade) {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return std::shared_ptr<const Adapter>();
    };
    std::lock_guard<std::mutex> lk(g_mu);
    const std::string cache_key = cascade ? "cascade:" + st_path : st_path;
    if (auto it = g_open.find(cache_key); it != g_open.end())
        if (auto sp = it->second.lock()) return sp;

    const int fd = ::open(st_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return fail("cannot open " + st_path);
    struct stat sb{};
    if (fstat(fd, &sb) != 0 || sb.st_size < 16) { ::close(fd); return fail("cannot stat " + st_path); }
    void* mp = mmap(nullptr, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mp == MAP_FAILED) return fail("cannot map " + st_path);

    std::shared_ptr<Adapter> ad(new Adapter());
    ad->path_ = st_path;
    ad->map_ = mp;
    ad->map_len_ = (size_t)sb.st_size;
    const uint8_t* base = (const uint8_t*)mp;
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    if (hlen == 0 || hlen > ad->map_len_ - 8 || hlen > ((uint64_t)1 << 28))
        return fail(st_path + ": not a safetensors file (header length)");
    ad->data0_ = base + 8 + hlen;
    const uint64_t data_len = ad->map_len_ - 8 - hlen;

    JParser jp{ (const char*)base + 8, (const char*)base + 8 + hlen };
    const JVal root = jp.val();
    if (!jp.ok || root.kind != JVal::Obj) return fail(st_path + ": the header is not JSON");
    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        const JVal* dt = kv.second.find("dtype");
        const JVal* sh = kv.second.find("shape");
        const JVal* of = kv.second.find("data_offsets");
        if (!dt || !sh || !of || of->arr.size() != 2) return fail(st_path + ": bad entry " + kv.first);
        /* G5: the adapter is F32 throughout. A bf16 re-save used to be skipped tensor by tensor,
         * which reads slot terms as absent and in_proj_a/b / the router as zero: silently wrong. */
        const bool bf16 = cascade && dt->str == "BF16";
        if (dt->str != "F32" && !bf16)
            return fail(st_path + ": tensor " + kv.first + " is " + dt->str +
                        "; the adapter must be F32 throughout (a re-save in another dtype?) (G5)");
        Ent e;
        uint64_t n = 1;
        const uint64_t bytes = bf16 ? 2 : 4;
        for (const JVal& d : sh->arr) {
            if (d.kind != JVal::Num || !std::isfinite(d.num) || d.num < 1 ||
                d.num > (double)(data_len / bytes) || std::trunc(d.num) != d.num ||
                n > data_len / bytes / (uint64_t)d.num)
                return fail(st_path + ": invalid shape for " + kv.first);
            e.shape.push_back((int64_t)d.num);
            n *= (uint64_t)d.num;
        }
        for (const auto& offset : of->arr)
            if (offset.kind != JVal::Num || !std::isfinite(offset.num) || offset.num < 0 ||
                offset.num > (double)data_len || std::trunc(offset.num) != offset.num)
                return fail(st_path + ": invalid offset for " + kv.first);
        e.lo = (uint64_t)of->arr[0].num;
        e.hi = (uint64_t)of->arr[1].num;
        if (e.hi < e.lo || (e.hi - e.lo) != n * bytes || (e.lo % bytes))
            return fail(st_path + ": tensor " + kv.first + " has offsets that do not match its shape");
        if (bf16) {
            e.expanded.resize(n);
            for (uint64_t i = 0; i < n; ++i) {
                uint16_t word;
                std::memcpy(&word, ad->data0_ + e.lo + 2 * i, sizeof(word));
                const uint32_t bits = (uint32_t)word << 16;
                std::memcpy(&e.expanded[i], &bits, sizeof(bits));
            }
        }
        ad->idx_.emplace(kv.first, std::move(e));
    }
    if (ad->idx_.empty()) return fail(st_path + ": no F32 tensors");

    /* The sidecar: <stem>.json beside the file. */
    std::string js = st_path;
    const size_t dot = js.rfind('.');
    if (dot != std::string::npos) js.erase(dot);
    js += ".json";
    std::string text;
    if (!read_file(js, &text))
        return fail(js + ": no sidecar (the loop's geometry comes from it; no silent defaults)");
    {
        JParser cp{ text.data(), text.data() + text.size() };
        const JVal croot = cp.val();
        if (!cp.ok || croot.kind != JVal::Obj) return fail(js + ": not JSON");
        if (cascade) {
            const auto* version = croot.find("version");
            if (!version || version->str != "hc-cascade-v4.0")
                return fail(js + ": expected hc-cascade-v4.0");
            const std::pair<const char*, double> expected[] = {
                {"num_hidden_layers",40}, {"hidden_size",2048}, {"hc_count",4}, {"num_experts",256},
                {"top_k",8}, {"router_refine_start",12}, {"router_refine_end",40}, {"hop2_start",12},
                {"hop2_end",28}, {"router_refine_rank",16}, {"router_max_logit_delta",2},
                {"hop2_query_rank",64}, {"hop2_router_rank",16}, {"hop2_out_rank",32}, {"rms_eps",1e-6},
            };
            for (const auto& item : expected) {
                const auto* v = croot.find(item.first);
                if (!v || v->kind != JVal::Num || v->num != item.second)
                    return fail(js + ": unsupported " + item.first);
            }
            const auto* lanes = croot.find("hop2_target_lanes");
            if (!lanes || lanes->arr.size() != 2 || lanes->arr[0].num != 2 || lanes->arr[1].num != 3)
                return fail(js + ": expected injection lanes 2 and 3");
            g_open[cache_key] = ad;
            return ad;
        }
        const JVal* lc = croot.find("loop_config");
        if (!lc || lc->kind != JVal::Obj) lc = &croot;
        /* With a `blocks` list each block states its core and passes; without one, the top level
         * states the one core. */
        const JVal* bl = lc->find("blocks");
        const bool multi = bl && bl->kind == JVal::Arr;
        for (const char* k : { "core_start", "core_end", "coda_lora_layers", "lora_rank", "lora_alpha" }) {
            if (multi && (!std::strcmp(k, "core_start") || !std::strcmp(k, "core_end"))) continue;
            const JVal* v = lc->find(k);
            if (!v || v->kind != JVal::Num) return fail(js + ": the sidecar has no number `" + k + "`");
        }
        if (multi) {
            if (bl->arr.empty()) return fail(js + ": the sidecar's `blocks` list is empty");
            for (size_t i = 0; i < bl->arr.size(); ++i) {
                const JVal& e = bl->arr[i];
                if (e.kind != JVal::Obj) return fail(js + ": blocks[" + std::to_string(i) + "] is not an object");
                for (const char* k : { "core_start", "core_end", "passes" }) {
                    const JVal* v = e.find(k);
                    if (!v || v->kind != JVal::Num)
                        return fail(js + ": blocks[" + std::to_string(i) + "] has no number `" + k + "`");
                }
            }
        }
        cfg_from_json(croot, &ad->cfg_);
        if (std::string e = sidecar_guards(croot, *lc, &ad->cfg_); !e.empty()) return fail(js + ": " + e);
    }
    /* G6, G7, G9: the tensors against each other and the sidecar. */
    if (std::string e = tensor_guards(*ad); !e.empty()) return fail(st_path + ": " + e);

    /* The slot cap's override (Config::t_max): 3 is Strata's rule. */
    if (const char* e = std::getenv("RADIANCE_LOOP_TMAX"); e && *e) ad->cfg_.t_max = std::atoi(e);
    g_open[cache_key] = ad;
    return ad;
}

TensorView Adapter::get(const std::string& name) const {
    TensorView v = get_unmarked(name);
    if (v.ok()) {
        std::lock_guard<std::mutex> lk(rmu_);
        read_.insert(name);
    }
    return v;
}

TensorView Adapter::get_unmarked(const std::string& name) const {
    TensorView v;
    auto it = idx_.find(name);
    if (it == idx_.end()) return v;
    v.data = it->second.expanded.empty()
        ? reinterpret_cast<const float*>(data0_ + it->second.lo) : it->second.expanded.data();
    v.shape = it->second.shape;
    return v;
}

std::vector<std::string> Adapter::names() const {
    std::vector<std::string> out;
    for (const auto& kv : idx_) out.push_back(kv.first);
    return out;
}

std::vector<std::string> Adapter::unread() const {
    std::lock_guard<std::mutex> lk(rmu_);
    std::vector<std::string> out;
    for (const auto& kv : idx_)
        if (!read_.count(kv.first)) out.push_back(kv.first);
    return out;
}

bool Adapter::has_prefix(const std::string& pf) const {
    auto it = idx_.lower_bound(pf);
    return it != idx_.end() && it->first.compare(0, pf.size(), pf) == 0;
}

int64_t Adapter::wide(const std::string& pf) const {
    const TensorView v = get(pf + "workspace_entry.g_mix_base");
    return v.ok() ? v.dim(0) : 0;
}

void slot_idx(const Config& c, int T, int p, int64_t n_slots, int* pi, int* ri) {
    int64_t cap = n_slots - 1;
    const int ms = c.max_slot();
    if (ms >= 0 && ms < cap) cap = ms;
    if (cap < 0) cap = 0;
    auto clamp = [&](int64_t v) { return (int)(v < 0 ? 0 : (v > cap ? cap : v)); };
    *pi = clamp(p - 1);
    *ri = clamp((int64_t)T - 1 - p);
}

LoraPair fold_lora(const Adapter& ad, const std::string& prefix, int T, int p) {
    LoraPair out;
    const TensorView a = ad.get(prefix + ".lora_a"), b = ad.get(prefix + ".lora_b");
    if (!a.ok() || !b.ok() || a.shape.size() != 2 || b.shape.size() != 2 || b.dim(1) != a.dim(0))
        return out;
    const int64_t r = a.dim(0), in = a.dim(1), o = b.dim(0);
    const Config& c = ad.cfg();
    const float scale = (r > 0 && c.lora_alpha > 0.0) ? (float)(c.lora_alpha / (double)r)
                                                       : (r > 0 ? 1.0f : 0.0f);
    std::vector<float> gate((size_t)r, 1.0f);
    if (c.per_pass && p > 0) {
        const TensorView pd = ad.get(prefix + ".pass_delta"), rd = ad.get(prefix + ".rem_delta");
        if (pd.ok() && rd.ok() && pd.dim(1) == r && rd.dim(1) == r) {
            int pi = 0, ri = 0;
            slot_idx(c, T, p, pd.dim(0), &pi, &ri);
            for (int64_t j = 0; j < r; ++j)
                gate[(size_t)j] = gate[(size_t)j] + pd.data[pi * r + j] + rd.data[ri * r + j];
        }
    }
    out.r = r; out.in = in; out.out = o;
    out.A.assign(a.data, a.data + r * in);
    out.B.resize((size_t)(o * r));
    for (int64_t n = 0; n < o; ++n)
        for (int64_t j = 0; j < r; ++j)
            out.B[(size_t)(n * r + j)] = b.data[n * r + j] * (gate[(size_t)j] * scale);
    return out;
}

std::vector<uint16_t> stack_a(const std::vector<const LoraPair*>& mods, Span cols, int64_t r_each) {
    const int64_t K = cols.n();
    int64_t R = 0;
    for (const LoraPair* m : mods) R += (m && m->ok()) ? m->r : r_each;
    std::vector<uint16_t> out((size_t)(R * K), 0);
    int64_t j0 = 0;
    for (const LoraPair* m : mods) {
        if (!m || !m->ok()) { j0 += r_each; continue; }
        for (int64_t j = 0; j < m->r; ++j)
            for (int64_t k = 0; k < K; ++k)
                out[(size_t)((j0 + j) * K + k)] = bf(m->A[(size_t)(j * m->in + cols.lo + k)]);
        j0 += m->r;
    }
    return out;
}

std::vector<uint16_t> stack_b(const std::vector<BPiece>& pieces, int64_t R) {
    int64_t N = 0;
    for (const BPiece& q : pieces) N += q.rows.n();
    std::vector<uint16_t> out((size_t)(N * R), 0);
    int64_t n0 = 0;
    for (const BPiece& q : pieces) {
        if (q.p && q.p->ok())
            for (int64_t n = 0; n < q.rows.n(); ++n)
                for (int64_t j = 0; j < q.p->r; ++j)
                    out[(size_t)((n0 + n) * R + q.j0 + j)] =
                        bf(q.p->B[(size_t)((q.rows.lo + n) * q.p->r + j)]);
        n0 += q.rows.n();
    }
    return out;
}

EntryHost entry_static(const Adapter& ad, const std::string& pf) {
    EntryHost e;
    const std::string we = pf + "workspace_entry.";
    const TensorView a = ad.get(we + "entry_a"), b = ad.get(we + "entry_b");
    const TensorView ws = ad.get(we + "norm_s.weight");
    const TensorView wa = ad.get(we + "norm_a.weight");
    if (!a.ok() || !b.ok() || !ws.ok() || !wa.ok()) return e;
    const int64_t R = a.dim(0), D = b.dim(0);
    if (a.dim(1) != 2 * D || b.dim(1) != R || ws.dim(0) != D || wa.dim(0) != D) return e;
    e.A.resize((size_t)(R * 2 * D));
    for (int64_t j = 0; j < R; ++j) {
        for (int64_t k = 0; k < D; ++k) {
            e.A[(size_t)(j * 2 * D + k)]     = bf(a.data[j * 2 * D + k] * ws.data[k]);
            e.A[(size_t)(j * 2 * D + D + k)] = bf(a.data[j * 2 * D + D + k] * wa.data[k]);
        }
    }
    e.B.resize((size_t)(D * R));
    for (int64_t i = 0; i < D * R; ++i) e.B[(size_t)i] = bf(b.data[i]);
    e.w_s.assign(ws.data, ws.data + D);
    e.R = R; e.D = D;
    return e;
}

static bool slot_vec(const Adapter& ad, const std::string& base, const std::string& pass,
                     const std::string& rem, int T, int p, std::vector<float>* out) {
    const TensorView b = ad.get(base);
    if (!b.ok()) return false;
    const int64_t D = b.dim(0);
    out->assign(b.data, b.data + D);
    const TensorView ps = ad.get(pass), rs = ad.get(rem);
    if (ad.cfg().per_pass && ps.ok() && rs.ok() && ps.dim(1) == D && rs.dim(1) == D) {
        int pi = 0, ri = 0;
        slot_idx(ad.cfg(), T, p, ps.dim(0), &pi, &ri);
        for (int64_t k = 0; k < D; ++k)
            (*out)[(size_t)k] = (*out)[(size_t)k] + ps.data[pi * D + k] + rs.data[ri * D + k];
    }
    return true;
}

bool entry_pass(const Adapter& ad, int T, int p, std::vector<float>* gs, std::vector<float>* gm,
                int v4, const std::string& pf) {
    const bool rm = v4 < 0 ? ad.cfg().rms_match : v4 != 0;
    const std::string we = pf + "workspace_entry.";
    if (!slot_vec(ad, we + "g_state_base", we + "g_state_pass", we + "g_state_rem", T, p, gs))
        return false;
    for (float& v : *gs) v = std::tanh(v);
    if (!slot_vec(ad, we + "g_mix_base", we + "g_mix_pass", we + "g_mix_rem", T, p, gm))
        return false;
    if (rm)
        for (float& v : *gm) v = std::tanh(v);
    return true;
}

MixerHost mixer_static(const Adapter& ad, const std::string& bpf, int n) {
    MixerHost m;
    if (n < 0) n = ad.cfg().core_end - ad.cfg().core_start;
    if (n <= 0) return m;
    for (int i = 0; i < n; ++i) {
        const std::string pf = bpf + "core_steps." + std::to_string(i) + ".mixer.";
        const TensorView a = ad.get(pf + "mix_a"), b = ad.get(pf + "mix_b"), w = ad.get(pf + "norm.weight");
        if (!a.ok() || !b.ok() || !w.ok()) return MixerHost{};
        const int64_t R = a.dim(0), D = a.dim(1);
        if (b.dim(0) != D || b.dim(1) != R || w.dim(0) != D) return MixerHost{};
        if (i == 0) {
            m.R = R; m.D = D; m.n = n;
            m.A_all.resize((size_t)(n * R * D));
            m.B.resize((size_t)n);
        } else if (R != m.R || D != m.D) {
            return MixerHost{};
        }
        uint16_t* dst = m.A_all.data() + (size_t)i * (size_t)(R * D);
        for (int64_t j = 0; j < R; ++j)
            for (int64_t k = 0; k < D; ++k) dst[j * D + k] = bf(a.data[j * D + k] * w.data[k]);
        m.B[(size_t)i].resize((size_t)(D * R));
        for (int64_t q = 0; q < D * R; ++q) m.B[(size_t)i][(size_t)q] = bf(b.data[q]);
    }
    return m;
}

bool mixer_pass(const Adapter& ad, int i, int T, int p, std::vector<float>* g, std::vector<float>* k1,
                int v4, const std::string& bpf) {
    const bool rm = v4 < 0 ? ad.cfg().rms_match : v4 != 0;
    const std::string pf = bpf + "core_steps." + std::to_string(i) + ".mixer.";
    if (!slot_vec(ad, pf + "gamma", pf + "gamma_pass", pf + "gamma_rem", T, p, g))
        return false;
    if (!slot_vec(ad, pf + "delta_kappa", pf + "dkappa_pass", pf + "dkappa_rem", T, p, k1))
        return false;
    if (rm) {
        for (float& v : *g) v = std::tanh(v);
        for (float& v : *k1) v = 1.0f + std::tanh(v);
    } else {
        for (float& v : *k1) v = 1.0f + v;
    }
    return true;
}

std::string core_key(int i, const char* module, const std::string& pf) {
    return pf + "core_steps." + std::to_string(i) + ".layer." + module;
}
std::string coda_key(int j, const char* module) {
    return "coda." + std::to_string(j) + "." + module;
}

}  /* namespace loopq */
