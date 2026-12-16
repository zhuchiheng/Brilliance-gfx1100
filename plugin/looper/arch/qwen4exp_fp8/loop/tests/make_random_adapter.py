#!/usr/bin/env python3
"""make_random_adapter.py -- a seeded looped adapter for Qwen3.8-Flash-Next in the loader's format.

The format is the loader's (docs/LOOP.md): <stem>.safetensors (every tensor F32) and
<stem>.json ({"loop_config": {...}}) beside it. numpy only.

Styles:
  random  every path carries signal (contract section 5): g_state_base / g_mix_base ~0.3, gamma
          ~0.1, delta_kappa ~0.01, LoRA B std 1/sqrt(r), A std 1/sqrt(in), slot terms std 0.05.
          For the graph and module tests.
  zero    the trainer's step-0 state under v4 (jasontitus init): every gate 0 and every LoRA B 0,
          entry_b / mix_b std 1/sqrt(rank). The entry returns the anchor, the mixers and LoRAs
          add nothing, so T = 2 reproduces the stock stream (exactly, in exact arithmetic).
  init    design/trainer.md section 4.3's planned non-zero init: g_state_base atanh(0.1),
          g_mix_base and gamma 0.1, delta_kappa 0, entry_b / mix_b std 1/sqrt(rank), LoRA B 0.
          An untrained loop that does something: T = 2 is not stock.

Usage: make_random_adapter.py OUT_STEM [--style random|zero|init] [--seed N] [--core 16 32]
       [--coda 8] [--slots 7] [--t-max 2|null] [--v4 0|1] [--rank 16] [--mix-rank 128]
       [--lora-b-std F] [--slot-std F] [--no-ab] [--no-router] [--no-router-pass]
       [--blocks 8-16x2,24-32x2]
  --lora-b-std / --slot-std override the style's LoRA B and slot-term (pass/rem) values (e.g. init with
  small non-zero LoRAs so the LoRA sites change the output); --no-ab drops linear_attn.in_proj_a/b,
  --no-router drops mlp.gate, --no-router-pass drops only mlp.gate's pass_delta/rem_delta (the loader
  zero-fills a missing LoRA pair and treats a missing slot term as gate 1). For the site-set tests.
  --blocks START-ENDxPASSES,...: a multi-block adapter (docs/LOOP.md, Multi-block) in place of --core: the
  sidecar's `blocks` list, block k's tensors under `blocks.{k}.` (a block of 1 pass: its LoRAs only,
  no entry or mixers), and the coda (--coda layers) from the last block's end (`coda_start`).
"""
import argparse
import json
import math
import struct
import sys

import numpy as np

HIDDEN, HC = 2560, 4
D = HIDDEN * HC
N_LAYERS = 48
# Qwen3.8-Flash-Next: 12 x [GDN, GDN, GDN, QSA]
Q_HEADS, KV_HEADS, HEAD = 24, 2, 256
LIN_K_HEADS, LIN_V_HEADS, LIN_HEAD = 16, 48, 128
N_EXPERT, SHARED_FF = 512, 640


def is_full(layer):
    return layer % 4 == 3


def modules(layer):
    """(module name, in, out) of the LoRA targets of one layer (contract section 3.2)."""
    m = []
    if is_full(layer):
        m += [("self_attn.q_proj", HIDDEN, 2 * Q_HEADS * HEAD),
              ("self_attn.k_proj", HIDDEN, KV_HEADS * HEAD),
              ("self_attn.v_proj", HIDDEN, KV_HEADS * HEAD),
              ("self_attn.o_proj", Q_HEADS * HEAD, HIDDEN)]
    else:
        qk = LIN_K_HEADS * LIN_HEAD
        v = LIN_V_HEADS * LIN_HEAD
        m += [("linear_attn.in_proj_qkv", HIDDEN, 2 * qk + v),
              ("linear_attn.in_proj_z", HIDDEN, v),
              ("linear_attn.in_proj_a", HIDDEN, LIN_V_HEADS),
              ("linear_attn.in_proj_b", HIDDEN, LIN_V_HEADS),
              ("linear_attn.out_proj", v, HIDDEN)]
    m += [("mlp.gate", HIDDEN, N_EXPERT),
          ("mlp.shared_expert.gate_proj", HIDDEN, SHARED_FF),
          ("mlp.shared_expert.up_proj", HIDDEN, SHARED_FF),
          ("mlp.shared_expert.down_proj", SHARED_FF, HIDDEN)]
    return m


def write_safetensors(path, tensors):
    header = {}
    off = 0
    blobs = []
    for name, arr in tensors:
        a = np.ascontiguousarray(arr, dtype="<f4")
        n = a.nbytes
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + n]}
        blobs.append(a)
        off += n
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for a in blobs:
            f.write(a.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--style", choices=["random", "zero", "init"], default="random")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--core", type=int, nargs=2, default=[16, 32], metavar=("START", "END"))
    ap.add_argument("--coda", type=int, default=8)
    ap.add_argument("--slots", type=int, default=7)
    ap.add_argument("--t-max", default="2")
    ap.add_argument("--v4", type=int, default=1)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--mix-rank", type=int, default=128)
    ap.add_argument("--lora-b-std", type=float, default=None)
    ap.add_argument("--slot-std", type=float, default=None)
    ap.add_argument("--init-scale", type=float, default=1.0,
                    help="init style: multiply its non-zero gates (tanh g_state 0.1, g_mix 0.1, gamma 0.1) by this")
    ap.add_argument("--no-ab", action="store_true")
    ap.add_argument("--no-router", action="store_true")
    ap.add_argument("--no-router-pass", action="store_true")
    ap.add_argument("--no-loop", action="store_true",
                    help="LoRAs only (the one-pass control): no entry or mixers")
    ap.add_argument("--blocks", default=None,
                    help="multi-block: START-ENDxPASSES,... (e.g. 8-16x2,24-32x2); overrides --core")
    a = ap.parse_args()
    # (start, end, passes, prefix) a block; one block with no prefix without --blocks.
    if a.blocks:
        blocks = []
        for k, item in enumerate(a.blocks.split(",")):
            try:
                rng_s, passes = item.strip().split("x")
                bs, be = (int(v) for v in rng_s.split("-"))
                blocks.append((bs, be, int(passes), f"blocks.{k}."))
            except ValueError:
                sys.exit(f"--blocks: {item!r} is not START-ENDxPASSES")
        prev_end = 1
        for bs, be, bpass, _ in blocks:
            if not (prev_end <= bs < be) or not (1 <= bpass <= 8):
                sys.exit("--blocks: blocks must be in layer order, disjoint, start at layer >= 1, "
                         "and have 1 to 8 passes")
            prev_end = be
        extra = sum((bp - 1) * (be - bs) for bs, be, bp, _ in blocks)
        if extra > N_LAYERS:
            sys.exit(f"--blocks: sum (passes - 1) x layers = {extra} > {N_LAYERS}: the virtual layer "
                     "ids would reach the vision tower's")
    else:
        blocks = [(a.core[0], a.core[1], 0, "")]
    cs, ce = blocks[0][0], blocks[-1][1]
    if not (1 <= cs < ce and ce + a.coda <= N_LAYERS):
        sys.exit("core/coda do not fit 40 layers")
    rng = np.random.default_rng(a.seed)
    r, R, S = a.rank, a.mix_rank, a.slots
    style = a.style

    def randn(*shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype(np.float32)

    def const(shape, v):
        return np.full(shape, v, dtype=np.float32)

    def gate(base_random, base_init):
        if style == "random":
            return base_random + randn(D, std=0.02)
        return const(D, base_init)

    def slot():
        if a.slot_std is not None:
            return randn(S, D, std=a.slot_std)
        return randn(S, D, std=0.05) if style == "random" else const((S, D), 0.0)

    t = []

    def loop_tensors(bpf, n):
        b_std = 1.0 / math.sqrt(R)
        we = bpf + "workspace_entry."
        out = [(we + "entry_a", randn(R, 2 * D, std=1.0 / math.sqrt(2 * D))),
               (we + "entry_b", randn(D, R, std=b_std)),
               (we + "norm_s.weight", 1.0 + (randn(D, std=0.05) if style == "random" else const(D, 0.0))),
               (we + "norm_a.weight", 1.0 + (randn(D, std=0.05) if style == "random" else const(D, 0.0))),
               (we + "g_state_base", gate(0.3, {"zero": 0.0, "init": math.atanh(0.1 * a.init_scale)}.get(style, 0.0))),
               (we + "g_mix_base", gate(0.3, {"zero": 0.0, "init": 0.1 * a.init_scale}.get(style, 0.0))),
               (we + "g_state_pass", slot()), (we + "g_state_rem", slot()),
               (we + "g_mix_pass", slot()), (we + "g_mix_rem", slot())]
        for i in range(n):
            pf = f"{bpf}core_steps.{i}.mixer."
            out += [(pf + "norm.weight", 1.0 + (randn(D, std=0.05) if style == "random" else const(D, 0.0))),
                    (pf + "mix_a", randn(R, D, std=1.0 / math.sqrt(D))),
                    (pf + "mix_b", randn(D, R, std=b_std)),
                    (pf + "gamma", gate(0.1, {"zero": 0.0, "init": 0.1 * a.init_scale}.get(style, 0.0))),
                    (pf + "delta_kappa", gate(0.01, 0.0)),
                    (pf + "gamma_pass", slot()), (pf + "gamma_rem", slot()),
                    (pf + "dkappa_pass", slot()), (pf + "dkappa_rem", slot())]
        return out

    def lora(prefix, n_in, n_out, core):
        if a.no_ab and prefix.endswith(("in_proj_a", "in_proj_b")):
            return []
        if a.no_router and prefix.endswith("mlp.gate"):
            return []
        b_std = a.lora_b_std if a.lora_b_std is not None else (1.0 / math.sqrt(r) if style == "random" else 0.0)
        out = [(prefix + ".lora_a", randn(r, n_in, std=1.0 / math.sqrt(n_in))),
               (prefix + ".lora_b", randn(n_out, r, std=b_std) if b_std else const((n_out, r), 0.0))]
        if core and not (a.no_router_pass and prefix.endswith("mlp.gate")):
            s_std = a.slot_std if a.slot_std is not None else (0.05 if style == "random" else 0.0)
            for k in ("pass_delta", "rem_delta"):
                out.append((prefix + "." + k, randn(S, r, std=s_std) if s_std else const((S, r), 0.0)))
        return out

    # Each block: its entry and mixers (a block of more than one pass; the single block unless
    # --no-loop), then its layers' LoRAs.
    for bs, be, bp, bpf in blocks:
        if not a.no_loop and bp != 1:
            t += loop_tensors(bpf, be - bs)
        for i in range(be - bs):
            for mod, n_in, n_out in modules(bs + i):
                t += lora(f"{bpf}core_steps.{i}.layer.{mod}", n_in, n_out, True)
    for j in range(a.coda):
        for mod, n_in, n_out in modules(ce + j):
            t += lora(f"coda.{j}.{mod}", n_in, n_out, False)

    write_safetensors(a.stem + ".safetensors", t)
    t_max = None if a.t_max == "null" else int(a.t_max)
    geo = {"core_start": cs, "core_end": ce}
    if a.blocks:
        # No top-level core: an engine without multi-block support refuses the file.
        geo = {"blocks": [{"name": f"b{k}", "core_start": bs, "core_end": be, "passes": bp}
                          for k, (bs, be, bp, _) in enumerate(blocks)],
               "coda_start": ce}
    cfg = {"loop_config": {
        "arch": "qwen4_moe", "hidden_size": HIDDEN, "hc_mult": HC, "norm_eps": 1e-6,
        **geo, "coda_lora_layers": a.coda,
        "lora_rank": r, "lora_alpha": 2.0 * r, "mixer_rank": R, "entry_rank": R,
        "per_pass_conditioning": True, "mode": "gated_workspace", "loop_cd_omega": 0.0,
        "t_max": t_max, "slots": S, "delta_rms_match": bool(a.v4),
        "test_seed": a.seed, "test_style": style, "generator": "make_random_adapter.py v1",
        "one_pass_only": bool(a.no_loop), "lora_b_std": a.lora_b_std, "init_scale": a.init_scale, "slot_std": a.slot_std,
        "sites_dropped": [k for k, v in (("in_proj_a/b", a.no_ab), ("mlp.gate", a.no_router),
                                         ("mlp.gate pass terms", a.no_router_pass)) if v]}}
    with open(a.stem + ".json", "w") as f:
        json.dump(cfg, f, indent=1)
    n = sum(x[1].size for x in t)
    where = (", ".join(f"[{bs},{be})x{bp}" for bs, be, bp, _ in blocks) if a.blocks
             else f"core [{cs},{ce})")
    print(f"{a.stem}.safetensors: {len(t)} tensors, {n / 1e6:.1f}M params, style {style}, "
          f"{where} coda {a.coda}, v4 {bool(a.v4)}")


if __name__ == "__main__":
    main()
