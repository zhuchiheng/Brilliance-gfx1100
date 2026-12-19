/* Private Windows W6 order check, after ppc_profiles::classify. No I/O,
 * image loading, or admission. See core/plugin/loader.cpp and core/build/startup.cpp. */
#pragma once

#if defined(_WIN32)
#include "brt/ppc_profiles.h"
#include "plugin/registry.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace brl::brt::ppc_order {
using ppc_profiles::Family;
using ppc_launch::Digest;

// Exact loader spelling (including its slash before each directory and leaf).
// Rows are the complete visible plugin projection in discovery order. The
// authenticated manifest also covers the executable, runtime and dependencies.
struct Image {
    std::string path, name;
    std::uint32_t kind{};
    Digest sha{};
    bool operator==(const Image&) const = default;
};
struct Inventory {
    std::string build_root, homes;
    Digest binding{};  // independent, launch-specific manifest commitment
    std::vector<Image> images;
};

// Effective flags from stage_ after ABI validation. Reject unrepresented
// combinations. Plain requires an actual observation of all three flags.
enum class Flags { Unknown, Plain, Importer, Generic, Reference };
enum class Outcome { Unknown, FilteredAndClosed, Registered };
struct Stage {
    Image image;
    void* handle{};  // historical only for filtered modules
    Flags flags{};
    Outcome outcome{};
};
struct Trace {
    Digest binding{};
    std::vector<Stage> stages;
    void* selected{};
    std::string container_id, selected_name, selected_id;
    // Missing is distinct from a witnessed empty descriptor.
    std::optional<std::string> container_quant, selected_quant;
};

namespace detail {
// Each pass uses bytewise filename order within each home. The overlay
// precedes stock for ERNIE only. -1 means filtered before commit_.
struct Kernel {
    const char* name;
    Flags flags;
    int ernie, glm;
};
inline constexpr Kernel kernels[] = {
    {"libr4d_ernie55", Flags::Importer,  0, -1},
    {"glm",            Flags::Plain,    -1,  0},
    {"ktqi",           Flags::Plain,    -1, -1},
    {"libavx",         Flags::Plain,    -1,  3},
    {"libgeneric",     Flags::Generic,   2,  2},
    {"libr4d",         Flags::Importer,  1,  1},
    {"libref",         Flags::Reference, -1, 4},
    {"spechub",        Flags::Plain,    -1, -1},
};

// Stock gfx12 build layout from win/cmake/package.tsv, including KTQ.
// Keep the filename separate from the declared name. Each claim is
// (architecture, quantization, accepts imports), in loader order.
struct Claim {
    const char* id = nullptr;
    const char* quant = "";
    bool imports = true;
};
struct Architecture {
    const char* stem;
    const char* name;
    Claim claims[6];

    bool matches(const rad::Plugin& plugin) const {
        if (plugin.kind != RAD_PLUGIN_ARCH || plugin.name != name) return false;
        std::size_t i = 0;
        for (const auto& claim : claims) {
            if (!claim.id) break;
            if (i == plugin.arch_claims.size()) return false;
            const auto& actual = plugin.arch_claims[i++];
            if (actual.arch_id != claim.id || actual.quant != claim.quant ||
                actual.serves_imports != claim.imports) return false;
        }
        return i == plugin.arch_claims.size();
    }
};
inline constexpr Architecture architectures[] = {
    {"anima", "anima", {{"anima"}}},
    {"bailing_hybrid", "bailing_hybrid", {{"bailinghybrid"},
        {"bailinghybrid", "gguf_ftype_7", false},
        {"bailinghybrid", "gguf_ftype_15", false},
        {"bailinghybrid", "gguf_ftype_17", false},
        {"bailinghybrid", "gguf_ftype_18", false},
        {"bailinghybrid", "gguf_ftype_25", false}}},
    {"bailing_ktq", "bailing_ktq", {{"bailinghybrid", "ktq", false}, {"bailinghybrid", "exl3", false}}},
    {"breeze", "breeze", {{"breeze"}}},
    {"clef", "clef", {{"clef"},
        {"clef", "fp8_e4m3"},
        {"clef", "w8a8_fwht128", false}}},
    {"dat", "dat", {{"dat"}}},
    {"deepseek41", "deepseek41", {{"deepseek41"}}},
    {"embgemma2", "embgemma2", {{"embeddinggemma2"}}},
    {"ernie55", "ernie55", {{"ernie55"}}},
    {"esrgan", "esrgan", {{"esrgan"}}},
    {"fishomni", "fishomni", {{"fishomni", "bsgemm-moe"}}},
    {"flint", "flint", {{"flint"}}},
    {"flux3", "flux3", {{"flux3"}, {"flux3distilled"}}},
    {"gemma3", "gemma3", {{"gemma3"}}},
    {"gemma4", "gemma4", {{"gemma4"}}},
    {"gemma4_bf16", "gemma4_bf16", {{"gemma4", "compressed-tensors"}}},
    {"glm5next", "glm5next", {{"glm5next"}}},
    {"gptoss", "gptoss", {{"gptoss"}}},
    {"hunyuan3d2", "hunyuan3d2", {{"hunyuan3d2"}}},
    {"hyv3", "hyv3", {{"hyv3"},
        {"hyv3", "fp8"},
        {"hyv3", "gguf_ftype_15", false}}},
    {"hyv4flash", "hyv4flash", {{"hyv4flash"}}},
    {"ideogram46", "ideogram46", {{"ideogram46"}}},
    {"inkling2", "inkling2", {{"inkling2"}}},
    {"kandinskyimagesr", "kisr", {{"kandinskyimagesr"}}},
    {"krea2", "krea2", {{"krea2"}}},
    {"laya", "laya", {{"laya"}}},
    {"lfm2_bf16", "lfm2_bf16", {{"lfm2"}}},
    {"lfm3_bf16", "lfm3_bf16", {{"lfm3"}}},
    {"llama_fp8", "llama_fp8", {{"llama", "fp8_e4m3"}, {"llama"}}},
    {"ltx2", "ltx2", {{"ltx2"}}},
    {"ming3tts", "ming3tts", {{"ming3tts"}}},
    {"minimaxh3", "minimaxh3", {{"minimaxh3"}}},
    {"minimaxmusic3", "minimaxmusic3", {{"minimaxmusic3"}}},
    {"mistral3", "mistral3", {{"ministral3"},
        {"mistral3", "gguf_ftype_15", false},
        {"mistral3", "gguf_ftype_14", false}}},
    {"modernbert", "modernbert", {{"modernbert"}}},
    {"mossimage", "mossimage", {{"mossimage"}}},
    {"museglimmer", "museglimmer", {{"museglimmer"}, {"museglimmer", "compressed-tensors"}}},
    {"nemotron35_embed", "nemotron35_embed", {{"mistral3"}}},
    {"nemotronh", "nemotronh", {{"nemotronh"}}},
    {"nomicbert", "nomicbert", {{"nomicbert"}}},
    {"qwen35_bf16", "qwen35_bf16", {{"qwen35"}}},
    {"qwen35_fp8", "qwen35_fp8", {{"qwen35", "fp8_e4m3"},
        {"qwen35moe", "fp8_e4m3"},
        {"qwen35", "w8a8_fwht128", false},
        {"qwen35moe", "w8a8_fwht128", false}}},
    {"qwen3_embed", "qwen3_embed", {{"qwen3"}, {"qwen3", "w8a8_ffn_fwht128"}}},
    {"qwen3asr_bf16", "qwen3asr_bf16", {{"qwen3asr"}}},
    {"qwen3vl", "qwen3vl", {{"qwen3vl"}}},
    {"qwen4_ktq", "qwen4_ktq", {{"qwen4exp", "ktq", false},
        {"qwen4moe", "ktq", false},
        {"qwen4", "ktq", false},
        {"qwen4exp", "exl3", false},
        {"qwen4moe", "exl3", false},
        {"qwen4", "exl3", false}}},
    {"qwen4exp_fp8", "qwen4exp_fp8", {{"qwen4exp"}, {"qwen4exp", "gguf_ftype_15", false}}},
    {"qwenimage21", "qwenimage21", {{"qwenimage21"}}},
    {"qwenimageeditplus", "qwenimageeditplus", {{"qwenimageeditplus"}}},
    {"raon1mini", "raon1mini", {{"raon1mini"}}},
    {"readout_bf16", "readout_bf16", {{"readout"}}},
    {"readout_w8a8", "readout_w8a8", {{"readout", "w8a8_fwht128"}}},
    {"realplksr", "realplksr", {{"realplksr"}}},
    {"sdxl", "sdxl", {{"sdxl"}}},
    {"spark25_bf16", "spark25_bf16", {{"spark25"}, {"spark25", "w8a8_fwht128"}}},
    {"unlimitedocr_bf16", "unlimitedocr_bf16", {{"unlimitedocr"}}},
    {"wan", "wan", {{"wan"}}},
};
static_assert(std::size(architectures) == 57);
}  // namespace detail

// The caller must supply an independent verifier. authenticate checks the
// frozen inventory and job binding. observed checks the original stage-time
// mapped-file receipt and disposition, including release of filtered images.
// mapped rechecks each live registry handle against its protected file.
// selection verifies the protected header and the observed loader choice.
// Supply the unfiltered registry and the actual pick_arch result. This narrow
// policy accepts only exact stock claims, refusing fallback or missing data.
template<class Proof>
[[nodiscard]] bool matches(Family family, const Inventory& inv, const Trace& trace,
                           const std::vector<rad::Plugin>& plugins, const Proof& proof) noexcept try {
    const bool ernie = family == Family::Ernie55Iq3rsDspark;
    if (!ernie && family != Family::Glm53FlashMtp) return false;
    const std::size_t first = ernie ? 0 : 1;
    const auto staged_kernels = std::size(detail::kernels) - first;
    const std::size_t registered_kernels = ernie ? 3 : 5;
    constexpr auto tail = std::size(detail::architectures) + 1;
    if (inv.images.size() != staged_kernels + tail || trace.stages.size() != inv.images.size() ||
        plugins.size() != registered_kernels + tail || inv.binding == Digest{} ||
        trace.binding != inv.binding || !ppc_profiles::detail::root(inv.build_root)) return false;
    const auto stock = inv.build_root + "\\radiance_home";
    const auto overlay = inv.build_root + "\\radiance_home_ernie55";
    if (inv.homes != (ernie ? overlay + ";" + stock : stock) ||
        !proof.authenticate(family, inv)) return false;

    const std::string_view target = ernie ? "ernie55" : "glm5next";
    if (!trace.selected || trace.container_id != target || trace.selected_name != target ||
        trace.selected_id != target || !trace.container_quant || !trace.container_quant->empty() ||
        !trace.selected_quant || !trace.selected_quant->empty() || !proof.selection(trace)) return false;

    bool selected = false;
    for (std::size_t i = 0; i < inv.images.size(); ++i) {
        const auto& image = inv.images[i];
        const auto& stage = trace.stages[i];
        if (image.sha == Digest{} || image.name.empty() || image.name.find('\0') != std::string::npos ||
            stage.image != image || !stage.handle || !proof.observed(i, stage)) return false;
        // All kernels are staged simultaneously. A discarded base can be
        // reused by a later pass only after its witnessed release.
        for (std::size_t j = 0; j < i; ++j) {
            if (inv.images[j].name == image.name) return false;
            if (i < staged_kernels && trace.stages[j].handle == stage.handle) return false;
        }

        int order;
        bool pick = false;
        if (i < staged_kernels) {
            const auto& k = detail::kernels[first + i];
            const auto& home = (first + i == 0) ? overlay : stock;
            if (image.kind != RAD_PLUGIN_KERNEL || image.name != k.name || stage.flags != k.flags ||
                image.path != home + "/kernels/" + k.name + ".dll") return false;
            order = ernie ? k.ernie : k.glm;
            if (order < 0) {
                if (stage.outcome != Outcome::FilteredAndClosed) return false;
                continue;
            }
        } else {
            const auto index = i - staged_kernels;
            order = static_cast<int>(registered_kernels + index);
            if (stage.flags != Flags::Plain) return false;
            if (index < std::size(detail::architectures)) {
                const auto& arch = detail::architectures[index];
                const auto* stem = arch.stem;
                if (image.kind != RAD_PLUGIN_ARCH || image.name != arch.name ||
                    image.path != stock + "/architectures/" + stem + ".dll") return false;
                pick = target == stem;
            } else if (image.kind != RAD_PLUGIN_QUANT || image.name != "libquant" ||
                       image.path != stock + "/quantizers/libquant.dll") return false;
        }
        if (stage.outcome != Outcome::Registered ||
            static_cast<std::size_t>(order) >= plugins.size()) return false;
        const auto& p = plugins[static_cast<std::size_t>(order)];
        if (p.order != order || p.kind != image.kind || p.name != image.name ||
            p.path != image.path || p.handle != stage.handle ||
            p.reference != (stage.flags == Flags::Reference) || !proof.mapped(image, p.handle))
            return false;
        for (int j = 0; j < order; ++j)
            if (plugins[static_cast<std::size_t>(j)].handle == p.handle) return false;
        if (p.kind == RAD_PLUGIN_ARCH) {
            if (!detail::architectures[i - staged_kernels].matches(p)) return false;
        } else if (!p.arch_claims.empty()) return false;
        if (pick) {
            if (p.name != target || p.handle != trace.selected || p.arch_claims.size() != 1 ||
                p.arch_claims.front().arch_id != target || !p.arch_claims.front().quant.empty())
                return false;
            selected = true;
        } else {
            for (const auto& claim : p.arch_claims)
                if (claim.arch_id.empty() || (claim.arch_id == target && claim.quant.empty())) return false;
        }
    }
    return selected;
} catch (...) { return false; }

}  // namespace brl::brt::ppc_order
#endif
