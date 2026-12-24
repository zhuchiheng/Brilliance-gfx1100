// lptune_edit_probe.hip -- can LPTune's recurrent-state edit run on gfx1100, and what does it cost?
//
// LPTune (LatentPort, Strata POC #11358) is a learned edit to the live internal state of
// Qwen4-35B-A3B: once per continuing assistant response, after the prompt is processed and the first
// token is chosen, before that token is processed, it rewrites the recurrent memory of the 30 Gated
// DeltaNet layers. It touches no weight, no attention KV, no conv history, and adds no prompt token.
// The published edit kernel (integrations/llama.cpp/lptune.cu) is plain float math -- a per-(layer,
// head) RMS over the value axis plus a bias/gain step -- so it should port to HIP unchanged. Two
// questions this probe answers, neither needing the engine:
//   (a) CORRECTNESS: does a HIP port of the kernel reproduce a scalar host reference (the edit is
//       deterministic float math, so this is a near-bitwise check, not a tolerance check);
//   (b) COST: the edit is one launch over 30 layers x 32 heads x 128 columns. L40S measured it at a
//       0.255 ms median. This is the number that decides whether the edit is free against our
//       16.5 ms/step decode, or whether it earns its place at all.
//
// The state layout is the kernel's own: states[l] is a float[heads*dim*dim] block, element (v, k) of
// head h at states[l][h*dim*dim + v*dim + k] (value-major rows, key columns). The kernel gives one
// thread per key column k and reduces down the value axis v. The real engine's GDN anchor state may
// not be laid out this way -- that is the engine-integration question this probe deliberately does
// NOT answer; it answers "kernel + cost" first.
//
// Build (README):  . E:\software\_brilliance_probe\win\env.ps1
//                 hipcc --offload-arch=gfx1100 -O2 lptune_edit_probe.hip -o lptune_edit_probe.exe

#include "probe_common.h"

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

namespace {

constexpr int kHeads = 32;
constexpr int kDim   = 128;
constexpr int kCount = 30;                       // the 30 Gated DeltaNet layers
constexpr int kLayer = kHeads * kDim * kDim;     // floats per layer's state
constexpr int kGain  = kHeads * kDim;            // gain floats per layer

// lptune.cu passes the 30 per-layer state pointers BY VALUE (a small struct copied into param
// memory), not as a device array. Same here: the kernel reads states.layers[l] from param space.
struct live_state { float* layers[kCount]; };

// The edit, ported verbatim from lptune.cu's apply_lptune. One thread per key column k of one head
// of one layer: reduce s[v*dim + k]^2 over v, take the RMS, then s[v*dim+k] += scale*(bias+gain*(s/rms)).
// grid = (heads, count), block = dim. strength folds into scale (the published default is 0.07).
// bias/gain are slices of the packed adapter (lptune.cu passes weights and weights+layer*count); here
// they are uploaded as two buffers, so the kernel takes two pointers.
__global__ void apply_lptune(live_state states, const float* __restrict__ bias,
                             const float* __restrict__ gain, float scale) {
    const int l = blockIdx.y;
    const int h = blockIdx.x;
    const int k = threadIdx.x;
    const int off = h * kDim * kDim + k;
    float* s = states.layers[l] + off;
    const float* b = bias + (long)l * kLayer + off;
    const float g = gain[((long)l * kHeads + h) * kDim + k];

    float sum = 0.f;
    #pragma unroll 8
    for (int v = 0; v < kDim; ++v) {
        const float x = s[v * kDim];
        sum += x * x;
    }
    const float rms = sqrtf(sum * (1.f / kDim) + 1e-12f);
    #pragma unroll 8
    for (int v = 0; v < kDim; ++v) {
        const float old = s[v * kDim];
        s[v * kDim] = old + scale * (b[v * kDim] + g * (old / rms));
    }
}

// Scalar host reference: same arithmetic, same order, per (layer, head, key column). Kept in the same
// loop shape so a bitwise mismatch points at the kernel, not at a reordering.
void host_reference(std::vector<float>& state, const float* bias, const float* gain, float scale,
                    int l, int h) {
    float* s = state.data() + (size_t)l * kLayer + h * kDim * kDim;
    const float* b = bias + (size_t)l * kLayer + h * kDim * kDim;
    for (int k = 0; k < kDim; ++k) {
        const float g = gain[((size_t)l * kHeads + h) * kDim + k];   // one gain a key column
        float sum = 0.f;
        for (int v = 0; v < kDim; ++v) {
            const float x = s[v * kDim + k];
            sum += x * x;
        }
        const float rms = std::sqrt(sum * (1.f / kDim) + 1e-12f);
        for (int v = 0; v < kDim; ++v) {
            const float old = s[v * kDim + k];
            s[v * kDim + k] = old + scale * (b[v * kDim + k] + g * (old / rms));
        }
    }
}

}   // namespace

int main() {
    probe::device_line();

    // The adapter is weights = [count][kLayer + kGain]: bias (kLayer per layer) then gain (kGain per
    // layer). Packed exactly as lptune.cpp uploads it. ~63 MB at these shapes.
    const size_t n_weights = (size_t)kCount * (kLayer + kGain);
    std::vector<float> h_weights(n_weights);
    // Deterministic pseudo-adapter: bias small, gain near 1, so the edit is a mild reweighting rather
    // than a blow-up. Same values every run (the four-guards "repeat determinism" check needs it).
    for (size_t i = 0; i < n_weights; ++i) {
        const double t = (double)i;
        h_weights[i] = (float)(0.02 * std::sin(t * 1.7) + 0.9 * std::cos(t * 0.31));
    }
    // bias = first kLayer of each layer's slice, gain = the rest.
    std::vector<float> h_bias((size_t)kCount * kLayer);
    std::vector<float> h_gain((size_t)kCount * kGain);
    for (int l = 0; l < kCount; ++l) {
        for (int j = 0; j < kLayer; ++j) h_bias[(size_t)l * kLayer + j] = h_weights[(size_t)l * (kLayer + kGain) + j];
        for (int j = 0; j < kGain; ++j)  h_gain[(size_t)l * kGain + j]  = h_weights[(size_t)l * (kLayer + kGain) + kLayer + j];
    }

    float* d_bias = nullptr;
    float* d_gain = nullptr;
    CK(hipMalloc(&d_bias, h_bias.size() * sizeof(float)));
    CK(hipMalloc(&d_gain, h_gain.size() * sizeof(float)));
    CK(hipMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_gain, h_gain.data(), h_gain.size() * sizeof(float), hipMemcpyHostToDevice));

    // One state buffer per layer, as the kernel expects (float* states[count]).
    std::vector<float*> d_states(kCount);
    const size_t state_bytes = (size_t)kLayer * sizeof(float);
    for (int l = 0; l < kCount; ++l) CK(hipMalloc(&d_states[l], state_bytes));

    // A synthetic state: value-major, deterministic, non-zero (a zero state makes the RMS degenerate).
    std::vector<float> h_state((size_t)kCount * kLayer);
    for (size_t i = 0; i < h_state.size(); ++i)
        h_state[i] = (float)(0.5 + 0.25 * std::sin((double)i * 0.013));

    std::vector<float> h_state_ref = h_state;   // host runs the same edit for the correctness check
    const float strength = 1.0f;
    const float scale = 0.07f * strength;       // lptune.cu hard-codes 0.07 * strength

    // Upload the state, run the edit on device, and run the same edit on the host copy.
    for (int l = 0; l < kCount; ++l)
        CK(hipMemcpy(d_states[l], h_state.data() + (size_t)l * kLayer, state_bytes, hipMemcpyHostToDevice));

    const dim3 grid(kHeads, kCount);
    const dim3 block(kDim);
    live_state s{};
    for (int l = 0; l < kCount; ++l) s.layers[l] = d_states[l];
    auto launch = [&] {
        apply_lptune<<<grid, block>>>(s, d_bias, d_gain, scale);
        CK(hipGetLastError());
    };

    // (a) correctness: one device edit vs one host edit, compared near-bitwise (same float math,
    // same loop order, so a mismatch points at the kernel, not at a reordering).
    launch();
    CK(hipDeviceSynchronize());
    h_state_ref = h_state;
    for (int l = 0; l < kCount; ++l)
        for (int h = 0; h < kHeads; ++h)
            host_reference(h_state_ref, h_bias.data(), h_gain.data(), scale, l, h);

    std::vector<float> dev_out((size_t)kCount * kLayer);
    double max_abs = 0;
    long n_bad = 0;
    for (int l = 0; l < kCount; ++l) {
        CK(hipMemcpy(dev_out.data() + (size_t)l * kLayer, d_states[l], state_bytes, hipMemcpyDeviceToHost));
        for (int j = 0; j < kLayer; ++j) {
            const double a = dev_out[(size_t)l * kLayer + j];
            const double b = h_state_ref[(size_t)l * kLayer + j];
            const double d = std::fabs(a - b);
            if (d > max_abs) max_abs = d;
            if (d > 1e-4) ++n_bad;
        }
    }
    std::printf("CORRECTNESS  max|dev-host| = %.3e   elements > 1e-4: %ld / %zu   %s\n",
                max_abs, n_bad, h_state_ref.size(), (n_bad == 0 ? "PASS" : "FAIL"));

    // Back to the initial state the correctness check started from: the edit is cumulative. The timed
    // launches still stack edits on each other, which is honest for cost -- the update is an
    // RMS-relative reweighting, so the state stays O(1) and the access pattern is the kernel's own.
    for (int l = 0; l < kCount; ++l)
        CK(hipMemcpy(d_states[l], h_state.data() + (size_t)l * kLayer, state_bytes, hipMemcpyHostToDevice));

    // (b) cost: the edit alone, timed on the GPU. This is the number that decides its place.
    probe::Timing t = probe::time_gpu(launch, 20);
    probe::report("lptune edit (30L x 32H x 128)", 0.0, t);
    std::printf("NOTE  L40S published edit median = 0.255 ms; ours = %.3f ms median. "
                "Decode step = 16.5 ms at 400K full residency (section 266; 8K is 15.08 ms), so the "
                "edit is %.2f%% of a 400K step.\n",
                t.median_ms, 100.0 * t.median_ms / 16.5);

    CK(hipFree(d_bias)); CK(hipFree(d_gain));
    for (int l = 0; l < kCount; ++l) CK(hipFree(d_states[l]));
    return 0;
}
