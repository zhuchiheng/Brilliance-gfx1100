"""Write the golden vectors for phase 2's GPU unit tests into golden/ (format: NOTES.md, "Golden vectors").

    .venv/bin/python -I make_golden.py [--adapter PATH] [--out golden]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_ref as L  # noqa: E402

SEED = 20261202
N = 4                                     # token rows per case
TP_CASES = [(2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3)]  # (T, p); T=4 uses the vLLM slot rule
MIX_STEPS = [0, 7, 15]
MIX_TP = [(2, 1), (3, 1), (3, 2), (4, 3)]
LORA_TP = [(2, 1), (3, 2)]
LORA_LAYERS = [("core", 0), ("core", 3), ("coda", 0), ("coda", 3)]   # GDN, QSA, GDN, QSA (+ MoE on all)


def hidden(rng: np.random.Generator, n: int) -> np.ndarray:
    """bf16 [n, D] rows with per-stream scales (0.5, 1, 2, 4) and a few large outlier channels."""
    x = rng.standard_normal((n, L.HC, L.H)).astype(np.float32)
    x *= np.array([0.5, 1.0, 2.0, 4.0], np.float32)[None, :, None]
    idx = rng.choice(L.H, 8, replace=False)
    x[:, :, idx] *= 20.0
    return L.bf16_round(x.reshape(n, L.D))


def stats(ref: np.ndarray, got: np.ndarray) -> dict:
    d = np.abs(ref.astype(np.float64) - got.astype(np.float64))
    return {"max_abs": float(d.max()), "max_rel_to_rowmax": float((d / np.abs(ref).max(axis=-1, keepdims=True)).max()),
            "mean_abs": float(d.mean())}


def build(t: dict) -> tuple[dict, dict]:
    """Return (arrays {relpath: f32 array}, manifest). Pure function of the adapter and SEED."""
    rng = np.random.default_rng(SEED)
    arr: dict[str, np.ndarray] = {}
    cases: list[dict] = []
    a = hidden(rng, N)
    m = L.bf16_round(a + 0.5 * hidden(rng, N))     # previous-pass output: correlated with the anchor
    x = L.bf16_round(m + 0.25 * hidden(rng, N))    # running state entering a core layer
    arr["inputs/anchor.npy"], arr["inputs/m_prev.npy"], arr["inputs/x.npy"] = a, m, x

    for T, p in TP_CASES:
        e = L.fold_entry(t, p, T)
        tag = f"entry_T{T}_p{p}"
        ref = L.workspace_entry(a, m, e)
        port = L.workspace_entry_port(a, m, e)
        arr.update({f"{tag}/gs.npy": e.gs, f"{tag}/gm.npy": e.gm, f"{tag}/out_f32.npy": ref,
                    f"{tag}/out_bf16.npy": L.bf16_round(ref), f"{tag}/out_port.npy": port})
        cases.append({"name": tag, "kind": "workspace_entry", "T": T, "p": p, "p_slot": e.p_slot, "r_slot": e.r_slot,
                      "inputs": {"anchor": "inputs/anchor.npy", "m_prev": "inputs/m_prev.npy"},
                      "port_vs_bf16": stats(L.bf16_round(ref), port)})

    for i in MIX_STEPS:
        for T, p in MIX_TP:
            mx = L.fold_mixer(t, i, p, T)
            tag = f"mixer_i{i}_T{T}_p{p}"
            ref = L.cross_pass_mixer(x, m, mx)
            port = L.cross_pass_mixer_port(x, m, mx)
            arr.update({f"{tag}/g.npy": mx.g, f"{tag}/dk.npy": mx.dk, f"{tag}/out_f32.npy": ref,
                        f"{tag}/out_bf16.npy": L.bf16_round(ref), f"{tag}/out_port.npy": port})
            cases.append({"name": tag, "kind": "cross_pass_mixer", "step": i, "layer": 16 + i, "T": T, "p": p,
                          "p_slot": mx.p_slot, "r_slot": mx.r_slot,
                          "inputs": {"x": "inputs/x.npy", "m_prev": "inputs/m_prev.npy"},
                          "port_vs_bf16": stats(L.bf16_round(ref), port)})

    xin: dict[int, np.ndarray] = {}
    for kind, idx in LORA_LAYERS:
        pfx = L.lora_prefix(kind, idx)
        tps = LORA_TP if kind == "core" else [(None, None)]
        for mod in L.layer_targets(t, pfx):
            k_in, _ = L.TARGET_SHAPES[mod]
            if k_in not in xin:
                xin[k_in] = L.bf16_round(rng.standard_normal((N, k_in)).astype(np.float32))
                arr[f"inputs/lora_x_{k_in}.npy"] = xin[k_in]
            for T, p in tps:
                lf = L.fold_lora(t, pfx, mod, 32.0, p, T)
                layer = (16 if kind == "core" else 32) + idx
                tag = f"lora_{kind}{idx}_{mod.replace('.', '_')}" + (f"_T{T}_p{p}" if T else "")
                if T in (None, 2):   # folded B kept for T=2 and coda only (size); A = bf16(lora_a) is not saved
                    arr[f"{tag}/b_eff.npy"] = lf.b_eff
                arr.update({f"{tag}/gate.npy": lf.gate,
                            f"{tag}/delta_f32.npy": L.lora_delta(xin[k_in], lf, "f32"),
                            f"{tag}/delta_vllm_bf16.npy": L.lora_delta(xin[k_in], lf, "vllm_bf16")})
                cases.append({"name": tag, "kind": "lora", "key_prefix": f"{pfx}.{mod}", "layer": layer,
                              "T": T, "p": p, "p_slot": lf.p_slot, "r_slot": lf.r_slot, "scale": lf.scale,
                              "in": k_in, "out": int(lf.b_eff.shape[0]), "rank": int(lf.a.shape[0]),
                              "inputs": {"x": f"inputs/lora_x_{k_in}.npy"}})

    for T in (2, 3):
        tag = f"loop_glue_T{T}"
        ref = L.loop_core(a, m, T, t)
        port = L.loop_core(a, m, T, t, port=True)
        arr.update({f"{tag}/out_bf16.npy": ref, f"{tag}/out_port.npy": port})
        cases.append({"name": tag, "kind": "loop_glue_identity_layers", "T": T,
                      "inputs": {"anchor": "inputs/anchor.npy", "m0": "inputs/m_prev.npy"},
                      "port_vs_bf16": stats(ref, port)})

    tag = "core_exit_omega0.15"
    arr[f"{tag}/out_f32.npy"] = L.core_exit(x, m, 0.15)
    cases.append({"name": tag, "kind": "core_exit", "omega": 0.15, "note": "not used by this checkpoint (omega 0)",
                  "inputs": {"m_last": "inputs/x.npy", "m_ref": "inputs/m_prev.npy"}})

    manifest = {"format": 1, "seed": SEED, "rows": N, "dtype": "<f4 (all files; bf16-valued where noted)",
                "max_slot_rule": "vLLM (t_max null -> no extra clamp)", "lora_alpha": 32.0, "cases": cases}
    return arr, manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=L.DEFAULT_ADAPTER)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden"))
    args = ap.parse_args()
    t = L.load_safetensors(args.adapter)
    arr, man = build(t)
    files = {}
    for rel, v in sorted(arr.items()):
        p = os.path.join(args.out, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.save(p, np.ascontiguousarray(v, dtype="<f4"))
        files[rel] = {"shape": list(v.shape), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]}
    man["adapter"] = {"path": args.adapter, "hf_revision": "6dd1db3e9e66ae80e29cfc816f604cc0960e0cec",
                      "sha256": "021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602"}
    man["files"] = files
    json.dump(man, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
    tot = sum(os.path.getsize(os.path.join(args.out, r)) for r in files)
    print(f"{len(man['cases'])} cases, {len(files)} files, {tot / 2**20:.1f} MiB -> {args.out}")


if __name__ == "__main__":
    main()
