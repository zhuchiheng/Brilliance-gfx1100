"""Python (numpy, fp32) reference of the Looped-Qwen3.8-Flash-Next loop math.

Source of truth: alesha-pro/Strata @ aebf1cfa, vllm_looped_qwen38/vllm_looped_qwen38/
  layers.py                      HCPreFoldedWorkspaceEntry, HCPreFoldedCrossPassMixer, fold_lora_pair,
                                 SlicedLoRALinear, _clamp_slot
  modeling_looped_qwen4_exp.py   _plan_qwen4_layer_loras, load_loop_adapters, forward (T >= 2 path)
  modeling_looped_qwen3_5.py     LoopedRuntimeConfig, _effective_max_slot, resolve_loop_config
  loop_guards.py                 outlier_guarded_loopcd_hidden, rms_match_fp32
Spec cross-checked: plan/looped-qfn/out/spike/SPIKE.md section 4. Where they differ the vLLM code wins;
see NOTES.md.

Conventions
- Hidden rows are [N, D] with D = hc * H = 4 * 2560 = 10240 (four 2560-wide Hyper-Connection streams).
- Every function takes and returns np.float32 arrays. "bf16" values are float32 arrays whose values are
  exactly representable in bf16 (see bf16_round).
- Weights follow the checkpoint (HF / torch nn.Linear) convention: A = lora_a [r, in], B = lora_b [out, r],
  y = x @ A.T @ B.T.
"""
from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

H = 2560          # hidden_size
HC = 4            # hc_count
D = H * HC        # 10240, the wide (4-stream) hidden
EPS = 1e-6        # config.rms_norm_eps for the grouped norms; rms_per_stream / rms_match hard-code 1e-6
CORE_START, CORE_END = 16, 32
N_CORE = CORE_END - CORE_START
N_CODA = 8

DEFAULT_ADAPTER = os.environ.get("LOOP_TEST_ADAPTER", "")   # Brilliance: no machine path; see ../README.md

# ----------------------------------------------------------------------------------------------
# Tiny safetensors reader (F32/F16/BF16/I32/I64 only; this checkpoint is all F32)
# ----------------------------------------------------------------------------------------------
_ST_DT = {"F32": np.float32, "F16": np.float16, "I32": np.int32, "I64": np.int64, "BF16": np.uint16}


def load_safetensors(path: str) -> Dict[str, np.ndarray]:
    """Return {name: float32 array} (read-only views of an mmap for F32; BF16 is widened)."""
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    (hlen,) = struct.unpack("<Q", mm[:8])
    header = json.loads(mm[8:8 + hlen].decode("utf-8"))
    base = 8 + hlen
    out: Dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dt = meta["dtype"]
        if dt not in _ST_DT:
            raise ValueError(f"{name}: unsupported dtype {dt}")
        s, e = meta["data_offsets"]
        arr = np.frombuffer(mm, dtype=np.dtype(_ST_DT[dt]).newbyteorder("<"), count=(e - s) // np.dtype(_ST_DT[dt]).itemsize,
                            offset=base + s).reshape(meta["shape"])
        if dt == "BF16":
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        out[name] = arr
    return out


def load_loop_json(adapter_path: str) -> dict:
    p = os.path.splitext(adapter_path)[0] + ".json"
    meta = json.load(open(p))
    return dict(meta.get("loop_config", meta))


# ----------------------------------------------------------------------------------------------
# bf16 + small helpers
# ----------------------------------------------------------------------------------------------
def bf16_round(x: np.ndarray) -> np.ndarray:
    """fp32 -> bf16 -> fp32 with round-to-nearest-even (torch's .to(bfloat16)). NaN/Inf passed through."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    r = ((u + 0x7FFF + lsb) >> 16) << 16
    r = r.astype(np.uint32)
    r[np.isinf(x)] = x.view(np.uint32)[np.isinf(x)]   # +-inf: mantissa is 0, keep as is
    r[np.isnan(x)] = np.uint32(0x7FC00000)             # canonical quiet NaN
    return r.view(np.float32).reshape(x.shape)


def f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def clamp_slot(idx: int, n_slots: int, max_slot: Optional[int] = None) -> int:
    """layers.py:_clamp_slot."""
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def effective_max_slot(t_max: Optional[int] = None, clamp_pass_idx: Optional[int] = None) -> Optional[int]:
    """vLLM _effective_max_slot. This checkpoint's JSON has t_max = null -> None (no extra clamp).
    Strata's engine defaults t_max = 3 -> max_slot 1 (differs for T >= 4; see NOTES.md)."""
    ms = max(0, int(t_max) - 2) if (t_max is not None and int(t_max) >= 2) else None
    if clamp_pass_idx is not None:
        cap = max(0, int(clamp_pass_idx))
        ms = cap if ms is None else min(ms, cap)
    return ms


STRATA_MAX_SLOT = 1  # loop_adapter.hpp:65 t_max = 3 default -> loop_adapter.cu:685 max_slot = t_max - 2


def pass_indices(p: int, T: int) -> Tuple[int, int]:
    """Pass p in 1..T-1 -> (p_idx, rem_idx) before clamping (load_loop_adapters)."""
    if not (1 <= p <= T - 1):
        raise ValueError(f"pass {p} out of range for T={T}")
    return p - 1, T - 1 - p


def rms_per_stream(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """[N, D] -> [N, D]: per (row, stream) sqrt(mean(x^2)+eps) broadcast over the stream (fp32)."""
    g = f32(x).reshape(*x.shape[:-1], HC, H)
    r = np.sqrt(np.mean(g * g, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps))
    return np.broadcast_to(r, g.shape).reshape(x.shape).astype(np.float32)


def grouped_rmsnorm(x: np.ndarray, w: Optional[np.ndarray], eps: float = EPS) -> np.ndarray:
    """GroupedStandardRMSNorm: per-stream x * rsqrt(mean(x^2)+eps) * w (gain w, NOT 1+w). w=None -> 1."""
    g = f32(x).reshape(*x.shape[:-1], HC, H)
    n = (g / np.sqrt(np.mean(g * g, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps))).reshape(x.shape)
    return n if w is None else (n * f32(w)).astype(np.float32)


def rms_match_fp32(src: np.ndarray, ref: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """loop_guards.rms_match_fp32: per ROW over the full last dim (all 4 streams together)."""
    s, r = f32(src), f32(ref)
    sr = np.sqrt(np.mean(s * s, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps))
    rr = np.sqrt(np.mean(r * r, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps))
    return (s * (rr / sr)).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Workspace entry (layers.py:HCPreFoldedWorkspaceEntry)
# ----------------------------------------------------------------------------------------------
@dataclass
class EntryFolded:
    norm_s_w: np.ndarray   # [D]
    norm_a_w: np.ndarray   # [D]
    entry_a: np.ndarray    # [R, 2D]   (checkpoint layout; vLLM stores its transpose)
    entry_b: np.ndarray    # [D, R]
    gs: np.ndarray         # [D]  tanh(g_state_base + g_state_pass[pi] + g_state_rem[ri])
    gm: np.ndarray         # [D]  g_mix_base + g_mix_pass[pi] + g_mix_rem[ri]  (no tanh)
    p_slot: int
    r_slot: int


def fold_entry(t: Dict[str, np.ndarray], p: int, T: int, max_slot: Optional[int] = None,
               per_pass: bool = True) -> EntryFolded:
    p_idx, rem_idx = pass_indices(p, T)
    gs = f32(t["workspace_entry.g_state_base"]).copy()
    gm = f32(t["workspace_entry.g_mix_base"]).copy()
    pi = ri = -1
    if per_pass and "workspace_entry.g_state_pass" in t:
        ns = t["workspace_entry.g_state_pass"].shape[0]
        pi, ri = clamp_slot(p_idx, ns, max_slot), clamp_slot(rem_idx, ns, max_slot)
        gs = gs + t["workspace_entry.g_state_pass"][pi] + t["workspace_entry.g_state_rem"][ri]
        gm = gm + t["workspace_entry.g_mix_pass"][pi] + t["workspace_entry.g_mix_rem"][ri]
    return EntryFolded(f32(t["workspace_entry.norm_s.weight"]), f32(t["workspace_entry.norm_a.weight"]),
                       f32(t["workspace_entry.entry_a"]), f32(t["workspace_entry.entry_b"]),
                       np.tanh(gs).astype(np.float32), gm.astype(np.float32), pi, ri)


def workspace_entry(anchor: np.ndarray, m_prev: np.ndarray, e: EntryFolded) -> np.ndarray:
    """vLLM-exact entry, fp32 weights. anchor, m_prev [N, D] (bf16 values). Returns fp32 [N, D] BEFORE the
    final bf16 cast (the model then does .to(bf16): apply bf16_round)."""
    af, sf = f32(anchor), f32(m_prev)
    ns = grouped_rmsnorm(sf, e.norm_s_w)
    na = grouped_rmsnorm(af, e.norm_a_w)
    s_hat = ns * rms_per_stream(af, 1e-6)
    cat = np.concatenate([ns, na], axis=-1)
    delta = (cat @ e.entry_a.T) @ e.entry_b.T
    return (af + e.gs * (s_hat - af) + e.gm * delta).astype(np.float32)


def workspace_entry_port(anchor: np.ndarray, m_prev: np.ndarray, e: EntryFolded) -> np.ndarray:
    """Emulation of SPIKE.md section 5's GPU dataflow (for tolerance calibration, NOT the truth):
    loop_entry_pre writes cat=[ns|na] as bf16 and h = bf16(anchor + gs*(s_hat-anchor)); lora_shrink with
    bf16 entry_a -> f32 t; lora_expand with bf16 entry_b, scale=gm, adds into bf16 h. Returns bf16 values."""
    af, sf = f32(anchor), f32(m_prev)
    ns = grouped_rmsnorm(sf, e.norm_s_w)
    na = grouped_rmsnorm(af, e.norm_a_w)
    h = bf16_round(af + e.gs * (ns * rms_per_stream(af, 1e-6) - af))
    cat = bf16_round(np.concatenate([ns, na], axis=-1))
    tt = cat @ bf16_round(e.entry_a).T
    return bf16_round(h + e.gm * (tt @ bf16_round(e.entry_b).T))


# ----------------------------------------------------------------------------------------------
# Cross-pass mixer (layers.py:HCPreFoldedCrossPassMixer)
# ----------------------------------------------------------------------------------------------
@dataclass
class MixerFolded:
    norm_w: np.ndarray   # [D]
    mix_a: np.ndarray    # [R, D]
    mix_b: np.ndarray    # [D, R]
    g: np.ndarray        # [D] gamma + gamma_pass[pi] + gamma_rem[ri]
    dk: np.ndarray       # [D] delta_kappa + dkappa_pass[pi] + dkappa_rem[ri]
    p_slot: int
    r_slot: int


def fold_mixer(t: Dict[str, np.ndarray], i: int, p: int, T: int, max_slot: Optional[int] = None,
               per_pass: bool = True) -> MixerFolded:
    pfx = f"core_steps.{i}.mixer."
    p_idx, rem_idx = pass_indices(p, T)
    g = f32(t[pfx + "gamma"]).copy()
    dk = f32(t[pfx + "delta_kappa"]).copy()
    pi = ri = -1
    if per_pass and pfx + "gamma_pass" in t:
        ns = t[pfx + "gamma_pass"].shape[0]
        pi, ri = clamp_slot(p_idx, ns, max_slot), clamp_slot(rem_idx, ns, max_slot)
        g = g + t[pfx + "gamma_pass"][pi] + t[pfx + "gamma_rem"][ri]
        dk = dk + t[pfx + "dkappa_pass"][pi] + t[pfx + "dkappa_rem"][ri]
    return MixerFolded(f32(t[pfx + "norm.weight"]), f32(t[pfx + "mix_a"]), f32(t[pfx + "mix_b"]),
                       g.astype(np.float32), dk.astype(np.float32), pi, ri)


def cross_pass_mixer(x: np.ndarray, m_prev: np.ndarray, mx: MixerFolded) -> np.ndarray:
    """vLLM-exact mixer. x = the running pass state entering core layer i, m_prev = the PREVIOUS pass's
    final core output (same for all 16 i). Returns fp32 before the bf16 cast."""
    u = grouped_rmsnorm(f32(m_prev), mx.norm_w)
    delta = (u @ mx.mix_a.T) @ mx.mix_b.T
    xf = f32(x)
    return (xf + mx.dk * xf + mx.g * delta).astype(np.float32)


def cross_pass_mixer_port(x: np.ndarray, m_prev: np.ndarray, mx: MixerFolded) -> np.ndarray:
    """Emulation of SPIKE.md section 5 (tolerance calibration only): u = bf16(gn(m; 1)); A' = bf16(mix_a * w)
    (norm gain folded into A); t = u @ A'^T in f32; h = bf16(x * (1+dk)); h = bf16(h + g * (t @ bf16(B)^T))."""
    u = bf16_round(grouped_rmsnorm(f32(m_prev), None))
    a_fold = bf16_round(mx.mix_a * mx.norm_w[None, :])
    tt = u @ a_fold.T
    h = bf16_round(f32(x) * (np.float32(1.0) + mx.dk))
    return bf16_round(h + mx.g * (tt @ bf16_round(mx.mix_b).T))


# ----------------------------------------------------------------------------------------------
# Projection LoRAs (layers.py:fold_lora_pair + SlicedLoRALinear)
# ----------------------------------------------------------------------------------------------
GDN_TARGETS = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a",
               "linear_attn.in_proj_b", "linear_attn.out_proj"]
QSA_TARGETS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
MOE_TARGETS = ["mlp.gate", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
               "mlp.shared_expert.down_proj"]
# (in, out) per target, HF row order of B's output: qkv=[q 2048|k 2048|v 6144], q_proj=24 heads x (q256|gate256)
TARGET_SHAPES = {
    "linear_attn.in_proj_qkv": (H, 10240), "linear_attn.in_proj_z": (H, 6144),
    "linear_attn.in_proj_a": (H, 48), "linear_attn.in_proj_b": (H, 48), "linear_attn.out_proj": (6144, H),
    "self_attn.q_proj": (H, 12288), "self_attn.k_proj": (H, 512), "self_attn.v_proj": (H, 512),
    "self_attn.o_proj": (6144, H),
    "mlp.gate": (H, 512), "mlp.shared_expert.gate_proj": (H, 640), "mlp.shared_expert.up_proj": (H, 640),
    "mlp.shared_expert.down_proj": (640, H),
}


def lora_prefix(kind: str, idx: int) -> str:
    """kind 'core': idx = core step i (layer 16+i) -> 'core_steps.i.layer'; 'coda': idx = j (layer 32+j) -> 'coda.j'."""
    if kind == "core":
        return f"core_steps.{idx}.layer"
    if kind == "coda":
        return f"coda.{idx}"
    raise ValueError(kind)


def layer_targets(t: Dict[str, np.ndarray], prefix: str) -> List[str]:
    """Targets present in the checkpoint for this layer (GDN or QSA, plus MoE router + shared expert)."""
    return [m for m in GDN_TARGETS + QSA_TARGETS + MOE_TARGETS if f"{prefix}.{m}.lora_a" in t]


@dataclass
class LoraFolded:
    a: np.ndarray        # [r, in]  bf16 values (vLLM folds with dtype = model dtype bf16)
    b_eff: np.ndarray    # [out, r] bf16 values: lora_b * (gate * alpha/r) per column, then bf16
    gate: np.ndarray     # [r] fp32: 1 + pass_delta[pi] + rem_delta[ri]  (ones for coda)
    scale: float         # alpha / r
    p_slot: int
    r_slot: int


def fold_lora(t: Dict[str, np.ndarray], prefix: str, module: str, lora_alpha: float = 32.0,
              p: Optional[int] = None, T: Optional[int] = None, per_pass: bool = True,
              max_slot: Optional[int] = None, to_bf16: bool = True) -> Optional[LoraFolded]:
    """fold_lora_pair. Core: pass p, T given. Coda: p=T=None (no pass terms, gate = 1)."""
    ka, kb = f"{prefix}.{module}.lora_a", f"{prefix}.{module}.lora_b"
    if ka not in t or kb not in t:
        return None
    a, b = f32(t[ka]), f32(t[kb])
    rank = a.shape[0]
    scale = (lora_alpha / float(rank)) if (rank > 0 and lora_alpha > 0.0) else (1.0 if rank > 0 else 0.0)
    gate = np.ones(rank, dtype=np.float32)
    pi = ri = -1
    if per_pass and p is not None and T is not None:
        p_idx, rem_idx = pass_indices(p, T)
        kp, kr = f"{prefix}.{module}.pass_delta", f"{prefix}.{module}.rem_delta"
        if kp in t and kr in t:
            ns = t[kp].shape[0]
            pi, ri = clamp_slot(p_idx, ns, max_slot), clamp_slot(rem_idx, ns, max_slot)
            gate = gate + t[kp][pi] + t[kr][ri]
    b_eff = (b * (gate * np.float32(scale))[None, :]).astype(np.float32)
    if to_bf16:
        a, b_eff = bf16_round(a), bf16_round(b_eff)
    return LoraFolded(a, b_eff, gate.astype(np.float32), float(scale), pi, ri)


def lora_delta(x: np.ndarray, lf: LoraFolded, mode: str = "f32") -> np.ndarray:
    """Delta added to the projection output y (shape [N, out]).
    mode 'f32'      : t = x @ A^T and delta = t @ B_eff^T in fp32 (what lora_shrink/expand compute; t is f32).
    mode 'vllm_bf16': SlicedLoRALinear with fp32_eval=False: t rounded to bf16, delta rounded to bf16
                      (torch bf16 matmuls); the caller then adds in bf16."""
    xf = f32(x)
    if mode == "f32":
        return ((xf @ lf.a.T) @ lf.b_eff.T).astype(np.float32)
    if mode == "vllm_bf16":
        tt = bf16_round(xf @ lf.a.T)
        return bf16_round(tt @ lf.b_eff.T)
    raise ValueError(mode)


def apply_lora(y: np.ndarray, x: np.ndarray, lf: Optional[LoraFolded], mode: str = "f32") -> np.ndarray:
    """y_out = y + delta (fp32, caller rounds). lf None -> y unchanged."""
    if lf is None:
        return f32(y)
    return (f32(y) + lora_delta(x, lf, mode)).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Core exit: LoopCD-Hidden (loop_guards.outlier_guarded_loopcd_hidden), riccati guard
# ----------------------------------------------------------------------------------------------
def core_exit(m_last: np.ndarray, m_ref: np.ndarray, omega: float = 0.0, rms_match: bool = True) -> np.ndarray:
    """Hidden handed to layer 32 after the last pass. omega 0 (this checkpoint) -> m_last unchanged.
    omega != 0 implemented for outlier_thresh 0 and thinking=True (the defaults):
    h = m + omega*(m - m_ref), then RMS-matched to m per row over the full D (all 4 streams together).
    m_ref is m_{T-2} (loop_cd_ref 'prev', i.e. the state before the last pass; m0 when T=2)."""
    if float(omega) == 0.0:
        return f32(m_last)
    mf, rf = f32(m_last), f32(m_ref)
    h = mf + np.float32(omega) * (mf - rf)
    if rms_match:
        h = rms_match_fp32(h, mf, 1e-6)
    return h.astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Loop glue (forward, T >= 2 core): entry -> 16 x (mixer -> layer) per pass
# ----------------------------------------------------------------------------------------------
LayerFn = Callable[[int, int, np.ndarray], np.ndarray]   # (pass p, core step i, x bf16 [N,D]) -> bf16 [N,D]


def loop_core(anchor: np.ndarray, m0: np.ndarray, T: int, t: Dict[str, np.ndarray],
              layer_fn: Optional[LayerFn] = None, max_slot: Optional[int] = None,
              omega: float = 0.0, port: bool = False) -> np.ndarray:
    """Run passes 1..T-1 after pass 0. anchor = h after layer 15's write, m0 = h after layer 31 (pass 0).
    layer_fn = the LoRA'd decoder layer 16+i for pass p (identity if None, for glue-only goldens).
    Every module boundary rounds to bf16, as the model's hidden is bf16. Returns the bf16 hidden fed to
    layer 32. T == 1 returns m0 unchanged (load_loop_adapters / forward early return)."""
    if T <= 1:
        return f32(m0)
    ent = workspace_entry_port if port else workspace_entry
    mix = cross_pass_mixer_port if port else cross_pass_mixer
    m_prev = f32(m0)
    m_penult = m_prev
    for p in range(1, T):
        m_penult = m_prev
        x = bf16_round(ent(anchor, m_prev, fold_entry(t, p, T, max_slot)))
        for i in range(N_CORE):
            x = bf16_round(mix(x, m_prev, fold_mixer(t, i, p, T, max_slot)))
            if layer_fn is not None:
                x = bf16_round(layer_fn(p, i, x))
        m_prev = x
    return bf16_round(core_exit(m_prev, m_penult, omega))
