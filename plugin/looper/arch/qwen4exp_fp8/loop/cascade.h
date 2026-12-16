/* HC-Cascade v4 attaches to the stock Qwen4 FFN. It owns no attention or recurrent state. */
#pragma once

/* Brilliance: the reasoning mask (abi/rad_reasoning_rows.h) comes in with arch/common/rad_loop_hook.h, at file scope. */

struct CascadeLayer {
    struct Matrix {
        size_t offset = 0;
        int elements = 0;
        RadOperand operand(const float* base) const {
            return praw(base + offset, RAD_F32, elements);
        }
    };
    Matrix refine_down, refine_up;
    Matrix query_down, query_up, router_down, router_up, out_down, out_up, gate;
    MoeQ refined;
    MoeQ hop2;
    const float* weights = nullptr;
    rad_buf unit = 0, rank = 0;
    rad_op refine_shrink = 0, refine_add = 0;
    rad_op refine_norm = 0, post_norm = 0, query_shrink = 0, query_expand = 0;
    rad_op router_shrink = 0, router_select = 0;
    rad_op output_norm = 0, output_shrink = 0, inject = 0;
};

struct Cascade {
    std::shared_ptr<const loopq::Adapter> adapter;
    float* device_weights = nullptr;
    std::vector<CascadeLayer> layers;
    int64_t rows = 0;
    rad_buf unit = 0, expert_unit = 0, rank = 0;
};
