# w8a16h: the shared-expert down GEMM at lossless f16 activations

`w8a16h` is a `gemm_nt_q` dtype for the shared expert's down projection on the rotated trunk
grid. It keeps the container's weight exactly as stored -- symmetric int8 codes with a bf16
scale per (row, 128 of K) at transform `fwht128`, the `i8a8h` planes -- and stops quantising the
activation: the gated quantiser additionally writes the rotated trunk as f16 (the values after
FWHT, before any rounding), and the GEMM runs that f16 plane against the stored i8 weight.

## Why it is basis-correct

The stored weight is `W*H` (Hadamard H, `H*H^T = I`) and the activation plane is `H*x`. The
product is `(W*H)^T (H*x) = W^T H^T H x = W^T x`: the rotation cancels, so the same bytes the
`i8a8h` row reads now feed an exact-rotation, quantiser-free activation side. Only the
activation's f16 narrowing (~11-bit mantissa) replaces the int8 grid's own rounding plus its
outlier loss; the weight side is bit-identical to what `i8a8h` reads today.

## Stored planes

`w8a16h` reuses `w8a16`'s stored form byte for byte (see `kernelcommon/rad_gpu_layout.h`,
`w8h_enc_layout` / `w8h_relayout`): codes as u8 offset-binary (`q + 128`) in the WMMA fragment
order, and one packed dword per (row-tile, group): low f16 = the scale, high f16 = the constant
that folds the +128 bias, exactly the pair the shared `halo_gemm_w8a16_m64` kernel already
consumes. The only added work is the bf16 -> f16 narrowing of the container's scale at relayout.

Scale range: the quantiser's law is `amax/127` with an all-zero group floored at 1.0, so a scale
drops below f16's least normal (2^-14) only when the rotated group's amax is under ~0.0078 --
there f16 goes subnormal, read back exactly by `__half2float` with at most ~0.4% relative error
on a term already negligible against the row's other groups. Reaching f16's flush-to-zero needs
amax under ~2^-17 and simply drops that tiny group's contribution.

## Wiring

- Row `halo_w8a16h_m64` in `libr3d/r3d_i8_gemm_rows.h`: M 1..64, K%128, N%16, group 128, dtype
  `w8a16h`; it launches the gfx11 wa16 kernel compiled from `libhalo` into `libr3d.dll`
  (`libr3d/CMakeLists.txt`), so the kernel body is unchanged code the w8a16 path already ships.
- Producer: `gated_had_quant_i8g_g128_bf16` gains an optional `rot_f16` output ([M, n_ff_shared]
  f16, the post-FWHT register values before quantisation). Codes and scales are written as
  before, so every consumer that is not the w8a16h row is byte-identical.
- Arch: `MoeQ::Config::shared_down_lossless` (env `RADIANCE_SHARED_DOWN_LOSSLESS=1` in
  `qwen4exp_fp8.cpp`). When set and the planes resolve, `pass()` issues the `w8a16h` row for
  rows <= 64 and the stock `i8a8h` step otherwise; unset, the graph is byte-identical (the fold
  into the gate_up epilogue stays on the i8 pair -- only the separate-quantiser form feeds
  `rot_f16`).

## What is covered statically, and what a build must confirm

`tests/relayout_parity_test.cpp` (w8a16h block) pins the layout contract: the rotated i8+bf16
g128 encoding is accepted by `w8a16h` and refused by `w8a16`, the unrotated pair is refused by
`w8a16h`, non-128 groups (g64, Q8_0/g32) are refused before any byte is written, and both
relayouts produce `w8a16`-sized planes.

rad-kbench enumerates device rows itself, but libref's `gemm_nt_q` oracle describes only the
i8/fp8/w4/w8/mxfp4 grids -- there is no reference recipe for an f16-activation w8 grid
(`ref_shapes.cpp`, `gemm_q_shape`), so a `w8a16h` case is counted as skipped, not failed, and
the 417-row gate is unaffected. The row is therefore checked by value the same way the GGUF
`w8a16` row is: not per-launch through the oracle, but through the engine's own hash gate.
After building, confirm:

1. `rad-kbench --op gemm_nt_q` still reports the same pass count with the new rows skipped.
2. Engine output hash unchanged with the flag unset (byte-identical default path), and the
   det-check prompt sane with it set.
3. An A/B at the real shapes -- M in {1, 4, 8, 16, 64}, N = 2048, K = 512 (ffn_down_shexp at
   tp=1; halve N per extra rank) -- against the `i8a8h` row: expect the f16 side to remove the
   quantiser's outlier loss; watch per-group subnormal scales only if a rotated group's amax
   approaches 2^-17.
