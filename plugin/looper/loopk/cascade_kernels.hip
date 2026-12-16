/* HC-Cascade v4 inference math. The learned matrices and reductions stay in FP32. */
#include "loopk.h"
#include <hip/hip_runtime.h>

namespace {

constexpr int kThreads = 128;
constexpr int kHidden = 2048;
constexpr int kExperts = 256;
constexpr int kTop = 8;

__device__ float bf16(uint16_t word) { return __uint_as_float((uint32_t)word << 16); }
__device__ uint16_t round_bf16(float value) {
    const uint32_t word = __float_as_uint(value);
    if ((word & 0x7fffffff) > 0x7f800000) return (word >> 16) | 0x40;
    return (word + 0x7fff + ((word >> 16) & 1)) >> 16;
}
__device__ float sum_block(float value, float* scratch) {
    const int t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    for (int n = kThreads / 2; n; n /= 2) {
        if (t < n) scratch[t] += scratch[t + n];
        __syncthreads();
    }
    return scratch[0];
}

__global__ void normalize(const uint16_t* x, const float* gain, float* out,
                          int width, int x_pitch, int out_pitch, float eps, float wadd) {
    __shared__ float scratch[kThreads];
    const int row = blockIdx.y, off = blockIdx.x * width, t = threadIdx.x;
    const auto* in = x + (size_t)row * x_pitch + off;
    auto* y = out + (size_t)row * out_pitch + off;
    float square = 0;
    for (int i = t; i < width; i += kThreads) {
        const float v = bf16(in[i]);
        square += v * v;
    }
    const float inv = rsqrtf(sum_block(square, scratch) / width + eps);
    for (int i = t; i < width; i += kThreads) {
        const float v = bf16(in[i]) * inv;
        y[i] = gain ? bf16(round_bf16(v * (gain[off + i] + wadd))) : v;
    }
}

template<class Input>
__global__ void shrink(const Input* x, const float* weight, float* out,
                      int k, int x_pitch, int out_pitch, int gate_col) {
    __shared__ float scratch[kThreads];
    const int row = blockIdx.y, col = blockIdx.x, t = threadIdx.x;
    const Input* in = x + (size_t)row * x_pitch;
    const float* w = weight + (size_t)col * k;
    float dot = 0;
    for (int i = t; i < k; i += kThreads) {
        float v;
        if constexpr (sizeof(Input) == 2) v = bf16(in[i]);
        else v = in[i];
        dot += v * w[i];
    }
    const float sum = sum_block(dot, scratch);
    if (!t) out[(size_t)row * out_pitch + col] = col == gate_col
        ? sum : sum / (1.0f + expf(-sum));
}

__device__ float project(const float* t, const float* w, int col, int rank) {
    float value = 0;
    for (int i = 0; i < rank; ++i) value += t[i] * w[col * rank + i];
    return value;
}

__global__ void expand(const float* t, const float* w, const float* extra, uint16_t* y,
                       int n, int rank, int t_pitch, int extra_pitch, int y_pitch, int mode) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) return;
    const float* h = t + (size_t)row * t_pitch;
    float value = project(h, w, col, rank);
    if (mode == 0) {
        y += (size_t)row * y_pitch;
        y[col] = round_bf16(bf16(y[col]) + 2.0f * tanhf(value * 0.5f));
    } else if (mode == 1) {
        const float* unit = extra + (size_t)row * extra_pitch;
        const float mean = (unit[col] + unit[kHidden + col] +
                            unit[2 * kHidden + col] + unit[3 * kHidden + col]) * 0.25f;
        y[(size_t)row * y_pitch + col] = round_bf16(mean + value);
    } else {
        const float uncertainty = 1.0f / (1.0f + expf(-(h[64] + extra[n])));
        value *= uncertainty * extra[col];
        auto& lane = y[(size_t)row * y_pitch + 2 * kHidden + col];
        lane = round_bf16(bf16(lane) + bf16(round_bf16(value)));
    }
}

/* Hop 2 keeps the sum of the frozen router and adapter logits in FP32 through top-k. */
__global__ void route(const float* t, const float* w, const uint16_t* logits, int32_t* ids,
                      uint16_t* scores, int t_pitch, int logit_pitch, int id_pitch, int score_pitch) {
    __shared__ float rank_score[kExperts];
    const int row = blockIdx.x, col = threadIdx.x;
    const float delta = project(t + (size_t)row * t_pitch, w, col, 16);
    rank_score[col] = bf16(logits[(size_t)row * logit_pitch + col]) + 2.0f * tanhf(delta * 0.5f);
    __syncthreads();
    if (col) return;
    float tops[kTop];
    float total = 0;
    for (int k = 0; k < kTop; ++k) {
        int best = 0;
        for (int i = 1; i < kExperts; ++i)
            if (rank_score[i] > rank_score[best]) best = i;
        const float v = rank_score[best];
        ids[(size_t)row * id_pitch + k] = best;
        rank_score[best] = -INFINITY;
        tops[k] = k ? expf(v - tops[0]) : v;
        if (k) total += tops[k];
    }
    tops[0] = 1.0f;
    total += 1.0f;
    for (int k = 0; k < kTop; ++k)
        scores[(size_t)row * score_pitch + k] = round_bf16(tops[k] / total);
}

const RadTensor* tensor(const RadArgs* a, int i) {
    const auto* t = rad_arg_in(a, i);
    return t && t->data ? t : nullptr;
}

bool matrix(const RadTensor* t, int dtype, int rows, int cols) {
    return t && t->dtype == dtype && t->rank == 2 && t->shape[0] == rows &&
           t->shape[1] == cols && t->stride[1] == 1 && t->stride[0] >= cols;
}
bool vector(const RadTensor* t, int size) {
    return t && t->dtype == RAD_F32 && t->rank == 1 && t->shape[0] == size && t->stride[0] == 1;
}

/* Rows go in grid.y, whose limit is 65535: a wider step is refused (RAD_E_SHAPE), never launched
 * short (tests/gpu_kernel_audit.py). */
constexpr int kMaxGridY = 65535;

}  // namespace

int loopk_dev_cascade_norm(const RadArgs* a, RadStream stream) {
    const auto *x = tensor(a, 0), *gain = tensor(a, 1), *y = tensor(a, 2);
    const int rows = y ? y->shape[0] : 0, width = rad_args_geti_or(a, "K", 0);
    const int groups = rad_args_geti_or(a, "groups", 0);
    if (rows <= 0 || rows > kMaxGridY || width != kHidden || (groups != 1 && groups != 4) ||
        !matrix(x, RAD_BF16, rows, width * groups) || !matrix(y, RAD_F32, rows, width * groups) ||
        (gain && !vector(gain, width * groups))) return RAD_E_SHAPE;
    normalize<<<dim3(groups, rows), kThreads, 0, (hipStream_t)stream>>>(
        (const uint16_t*)x->data, gain ? (const float*)gain->data : nullptr, (float*)y->data,
        width, x->stride[0], y->stride[0], rad_args_getf_or(a, "eps", 1e-6),
        rad_args_getf_or(a, "wadd", 0));
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

int loopk_dev_cascade_shrink(const RadArgs* a, RadStream stream) {
    const auto *x = tensor(a, 0), *w = tensor(a, 1), *y = tensor(a, 2);
    const int rows = y ? y->shape[0] : 0, k = rad_args_geti_or(a, "K", 0);
    const int rank = rad_args_geti_or(a, "R", 0), gate = rad_args_geti_or(a, "gate", -1);
    if (rows <= 0 || rows > kMaxGridY || (k != kHidden && k != 4 * kHidden) || rank < 1 || rank > 65 ||
        !x || (x->dtype != RAD_BF16 && x->dtype != RAD_F32) || !matrix(x, x->dtype, rows, k) ||
        !vector(w, k * rank) || !matrix(y, RAD_F32, rows, rank)) return RAD_E_SHAPE;
    const dim3 grid(rank, rows);
    if (x->dtype == RAD_BF16)
        shrink<<<grid, kThreads, 0, (hipStream_t)stream>>>(
            (const uint16_t*)x->data, (const float*)w->data, (float*)y->data, k,
            x->stride[0], y->stride[0], gate);
    else
        shrink<<<grid, kThreads, 0, (hipStream_t)stream>>>(
            (const float*)x->data, (const float*)w->data, (float*)y->data, k,
            x->stride[0], y->stride[0], gate);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

int loopk_dev_cascade_expand(const RadArgs* a, RadStream stream) {
    const auto *t = tensor(a, 0), *w = tensor(a, 1), *extra = tensor(a, 2), *y = tensor(a, 3);
    const int rows = y ? y->shape[0] : 0, mode = rad_args_geti_or(a, "mode", -1);
    const int n = mode == 1 ? kHidden : mode == 2 ? 2 * kHidden : kExperts;
    const int rank = mode == 1 ? 64 : mode == 2 ? 32 : 16;
    if (rows <= 0 || rows > kMaxGridY || mode < 0 || mode > 3 || !vector(w, n * rank) ||
        !matrix(t, RAD_F32, rows, mode == 2 ? 65 : rank) ||
        !matrix(y, RAD_BF16, rows, mode == 2 ? 4 * kHidden : n)) return RAD_E_SHAPE;
    if (mode == 3) {
        const auto *ids = tensor(a, 4), *scores = tensor(a, 5);
        if (!matrix(ids, RAD_I32, rows, kTop) || !matrix(scores, RAD_BF16, rows, kTop))
            return RAD_E_SHAPE;
        route<<<rows, kExperts, 0, (hipStream_t)stream>>>(
            (const float*)t->data, (const float*)w->data, (const uint16_t*)y->data,
            (int32_t*)ids->data, (uint16_t*)scores->data,
            t->stride[0], y->stride[0], ids->stride[0], scores->stride[0]);
    } else {
        if (mode == 1 && !matrix(extra, RAD_F32, rows, 4 * kHidden)) return RAD_E_SHAPE;
        if (mode == 2 && !vector(extra, n + 1)) return RAD_E_SHAPE;
        expand<<<dim3((n + kThreads - 1) / kThreads, rows), kThreads, 0, (hipStream_t)stream>>>(
            (const float*)t->data, (const float*)w->data, extra ? (const float*)extra->data : nullptr,
            (uint16_t*)y->data, n, rank, t->stride[0], mode == 1 ? extra->stride[0] : 0,
            y->stride[0], mode);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
