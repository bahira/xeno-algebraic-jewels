"""bench_plato_real.py — Live Qwen2.5-0.5B-Instruct Benchmark for Part 6 Plato's Key & Guarded J-56.

Uses cached local Qwen/Qwen2.5-0.5B-Instruct weights (local_files_only=True, BF16 weights /
FP32 slice ops to keep RAM low) and verifies C99 Part 6 primitives in `_build/xeno_jewels.dll`:

  1. Real 64-dim KV projections & hidden-state slices under:
       (a) Gauge rotation + scale (s=1.35) + small noise (Plato's Key recovery)
       (b) Realistic LoRA rank-16 perturbation (XENO-M1 v1 -> v2 on k_proj & q_proj)
     Measures train/held-out cosine gain, Top-8 retrieval recall@8, orth_err, adjoint error,
     and fit latency.
  2. Zero-rebuild C99 parity on real Qwen2.5-0.5B 64-dim KV keys:
       (a) xj_plato_giga_query_thermo (unchanged donor vs explicit forward-rotated receiver)
       (b) xj_plato_quad_dinkelbach_bb (unchanged donor vs brute-force on rotated keys, 0 FN)
  3. Skydive Duo Procrustes warm-start (80->896 audio, 768->896 vision) anchored to real
     Qwen2.5-0.5B 896-dim hidden states (clearly noting synthetic harmonic/patch inputs
     paired to real LLM embeddings since no external audio/image dataset is local).
  4. Guarded J-56 decoy-trap recovery vs clean isotropic control (0% false triggers).

MIT License. Zero fabricated numbers.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

REPO_ROOT = Path(__file__).resolve().parent.parent
DLL_PATH = REPO_ROOT / "python" / "_build" / "xeno_jewels.dll"
OUT_PATH = REPO_ROOT / "results" / "plato_real_bench.json"

PROMPTS = [
    (
        "In numerical linear algebra and formal verification, exact inner-product accumulation "
        "eliminates non-associativity across heterogeneous hardware. Consider a compact language "
        "model storing key-value states across twenty-four transformer layers with head dimension "
        "sixty-four. When an orthogonal rotation maps donor keys into receiver coordinates, the "
        "exact adjoint operator maps receiver queries back into donor space with zero rebuild."
    ),
    (
        "Certified branch-and-bound retrieval solves fractional quadratic objectives using "
        "spectral singular-value lower bounds and Dinkelbach parametric updates. Every pruned "
        "block carries an outward-rounded certificate ensuring zero false negatives relative to "
        "exhaustive evaluation over the full sequence length."
    ),
    (
        "Multimodal adapter bridges project compact audio filterbanks and visual patch descriptors "
        "into a frozen language model hidden manifold of dimension eight hundred ninety-six. "
        "Procrustes warm-start aligns the initial subspace orientation before fine-tuning so "
        "early cosine alignment starts far above random initialization."
    ),
    (
        "Attention sinks and adversarial decoy clusters can concentrate the top retrieved keys "
        "along a single spurious direction. A guarded orthogonal projection measures mean cosine "
        "concentration first and subtracts the dominant direction only when concentration crosses "
        "a strict threshold, leaving clean isotropic queries bit-for-bit untouched."
    ),
]


# ----------------------------------------------------------------------------
# C99 ctypes bindings
# ----------------------------------------------------------------------------

class _PlatoKey(ctypes.Structure):
    _fields_ = [
        ("dim", ctypes.c_int),
        ("scale", ctypes.c_double),
        ("R", ctypes.POINTER(ctypes.c_double)),
        ("orth_err", ctypes.c_double),
    ]


class _GigaResult(ctypes.Structure):
    _fields_ = [
        ("best_bucket", ctypes.c_uint64),
        ("best_code", ctypes.c_uint8),
        ("max_score", ctypes.c_double),
        ("log_z", ctypes.c_double),
        ("buckets_opened", ctypes.c_uint64),
        ("buckets_total", ctypes.c_uint64),
        ("exp_evals_used", ctypes.c_uint64),
        ("exp_evals_naive", ctypes.c_uint64),
    ]


class _QuadTerm(ctypes.Structure):
    _fields_ = [
        ("n_rows", ctypes.c_int),
        ("rows", ctypes.POINTER(ctypes.c_float)),
    ]


class _QuadIndex(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int),
        ("dim", ctypes.c_int),
        ("block_sz", ctypes.c_int),
        ("n_blocks", ctypes.c_int),
        ("keys", ctypes.POINTER(ctypes.c_float)),
        ("blk_L", ctypes.POINTER(ctypes.c_float)),
        ("blk_U", ctypes.POINTER(ctypes.c_float)),
        ("blk_mu", ctypes.POINTER(ctypes.c_float)),
        ("blk_R", ctypes.POINTER(ctypes.c_double)),
    ]


class _QuadResult(ctypes.Structure):
    _fields_ = [
        ("best_idx", ctypes.c_int),
        ("best_ratio", ctypes.c_double),
        ("best_num", ctypes.c_double),
        ("best_den", ctypes.c_double),
        ("iters", ctypes.c_int),
        ("blocks_opened", ctypes.c_uint64),
        ("blocks_total", ctypes.c_uint64),
    ]


def load_bound_lib() -> ctypes.CDLL:
    if not DLL_PATH.exists():
        raise FileNotFoundError(f"Missing DLL: {DLL_PATH}")
    if platform.system() == "Windows" and hasattr(os, "add_dll_directory"):
        cc = shutil.which("gcc") or shutil.which("clang")
        if cc:
            os.add_dll_directory(str(Path(cc).resolve().parent))
    lib = ctypes.CDLL(str(DLL_PATH))

    lib.xj_plato_key_free.argtypes = [ctypes.POINTER(_PlatoKey)]
    lib.xj_plato_key_free.restype = None

    lib.xj_plato_fit_procrustes.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_PlatoKey),
    ]
    lib.xj_plato_fit_procrustes.restype = ctypes.c_int

    lib.xj_plato_apply_forward.argtypes = [
        ctypes.POINTER(_PlatoKey),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.xj_plato_apply_forward.restype = None

    lib.xj_plato_apply_adjoint.argtypes = [
        ctypes.POINTER(_PlatoKey),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.xj_plato_apply_adjoint.restype = None

    lib.xj_giga_create.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.xj_giga_create.restype = ctypes.c_void_p

    lib.xj_giga_destroy.argtypes = [ctypes.c_void_p]
    lib.xj_giga_destroy.restype = None

    lib.xj_giga_query_thermo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(_GigaResult),
    ]
    lib.xj_giga_query_thermo.restype = None

    lib.xj_plato_giga_query_thermo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_PlatoKey),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(_GigaResult),
    ]
    lib.xj_plato_giga_query_thermo.restype = ctypes.c_int

    lib.xj_quad_index_build.argtypes = [
        ctypes.POINTER(_QuadIndex),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.xj_quad_index_build.restype = ctypes.c_int

    lib.xj_quad_index_free.argtypes = [ctypes.POINTER(_QuadIndex)]
    lib.xj_quad_index_free.restype = None

    lib.xj_plato_quad_dinkelbach_bb.argtypes = [
        ctypes.POINTER(_QuadIndex),
        ctypes.POINTER(_PlatoKey),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(_QuadTerm),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_QuadResult),
    ]
    lib.xj_plato_quad_dinkelbach_bb.restype = ctypes.c_int

    lib.xj_plato_j56_project_guarded.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.xj_plato_j56_project_guarded.restype = ctypes.c_int
    return lib


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def fit_c99_key(
    lib: ctypes.CDLL, A: np.ndarray, B: np.ndarray, max_iters: int = 40
) -> Tuple[_PlatoKey, float]:
    A_c = np.ascontiguousarray(A, dtype=np.float64)
    B_c = np.ascontiguousarray(B, dtype=np.float64)
    n, dim = A_c.shape
    key = _PlatoKey()
    t0 = time.perf_counter()
    rc = lib.xj_plato_fit_procrustes(
        A_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(n),
        int(dim),
        int(max_iters),
        ctypes.byref(key),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        raise RuntimeError(f"xj_plato_fit_procrustes failed with rc={rc} (n={n}, dim={dim})")
    return key, dt_ms


def key_to_numpy(key: _PlatoKey) -> Tuple[np.ndarray, float]:
    dim = int(key.dim)
    R = np.ctypeslib.as_array(key.R, shape=(dim, dim)).copy()
    return R, float(key.scale)


def apply_forward_batch(lib: ctypes.CDLL, key: _PlatoKey, X: np.ndarray) -> np.ndarray:
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    out = np.empty_like(X_c)
    for i in range(X_c.shape[0]):
        lib.xj_plato_apply_forward(
            ctypes.byref(key),
            X_c[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    return out


def apply_adjoint_batch(lib: ctypes.CDLL, key: _PlatoKey, Q: np.ndarray) -> np.ndarray:
    Q_c = np.ascontiguousarray(Q, dtype=np.float32)
    out = np.empty_like(Q_c)
    for i in range(Q_c.shape[0]):
        lib.xj_plato_apply_adjoint(
            ctypes.byref(key),
            Q_c[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    return out


def mean_cosine(A: np.ndarray, B: np.ndarray) -> float:
    na = np.linalg.norm(A, axis=1) + 1e-12
    nb = np.linalg.norm(B, axis=1) + 1e-12
    return float(np.mean(np.sum(A * B, axis=1) / (na * nb)))


def topk_recall(Q: np.ndarray, K: np.ndarray, Q_true: np.ndarray, K_true: np.ndarray, k: int = 8) -> float:
    scores_hat = Q @ K.T
    scores_true = Q_true @ K_true.T
    hits = 0
    for i in range(Q.shape[0]):
        top_hat = set(np.argpartition(-scores_hat[i], k)[:k].tolist())
        top_true = set(np.argpartition(-scores_true[i], k)[:k].tolist())
        hits += len(top_hat & top_true)
    return float(hits) / float(Q.shape[0] * k)


def random_orthogonal(rng: np.random.Generator, dim: int) -> np.ndarray:
    M = rng.standard_normal((dim, dim))
    Q, _ = np.linalg.qr(M)
    return Q.astype(np.float64)


# ----------------------------------------------------------------------------
# Real Qwen2.5-0.5B extraction & benchmarks
# ----------------------------------------------------------------------------

def extract_qwen_states(model_id: str) -> Dict[str, np.ndarray]:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, local_files_only=True, dtype=torch.bfloat16
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, local_files_only=True, torch_dtype=torch.bfloat16
        )
    model.eval()
    load_s = time.perf_counter() - t0
    hidden_sz = int(model.config.hidden_size)
    head_dim = int(hidden_sz // model.config.num_attention_heads)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    target_layer = 12
    layer = model.model.layers[target_layer]

    # Capture normalized hidden inputs to layer 12 attention and post-RoPE Q/K
    all_h_in: List[np.ndarray] = []
    all_k_rope: List[np.ndarray] = []
    all_q_rope: List[np.ndarray] = []
    all_h_out: List[np.ndarray] = []

    buf: Dict[str, torch.Tensor] = {}

    def norm_hook(_mod, _args, output):
        buf["h_in"] = output.detach()

    h1 = layer.input_layernorm.register_forward_hook(norm_hook)

    with torch.no_grad():
        for prompt in PROMPTS:
            inp = tok(prompt, return_tensors="pt")
            out = model(**inp, output_hidden_states=True)
            h_in = buf["h_in"][0].to(torch.float32)  # [S, 896]
            seq_len = int(h_in.shape[0])
            pos_ids = torch.arange(seq_len).unsqueeze(0)
            # Compute post-RoPE Q (head 0) & K (kv head 0) using actual layer weights
            w_q = layer.self_attn.q_proj.weight.to(torch.float32)
            b_q = layer.self_attn.q_proj.bias.to(torch.float32) if layer.self_attn.q_proj.bias is not None else None
            w_k = layer.self_attn.k_proj.weight.to(torch.float32)
            b_k = layer.self_attn.k_proj.bias.to(torch.float32) if layer.self_attn.k_proj.bias is not None else None
            q_raw = torch.nn.functional.linear(h_in, w_q, b_q).view(1, seq_len, n_q, head_dim).transpose(1, 2)
            k_raw = torch.nn.functional.linear(h_in, w_k, b_k).view(1, seq_len, n_kv, head_dim).transpose(1, 2)
            cos, sin = model.model.rotary_emb(k_raw, pos_ids)
            q_r, k_r = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)

            all_h_in.append(h_in.numpy())
            all_k_rope.append(k_r[0, 0].numpy())
            all_q_rope.append(q_r[0, 0].numpy())
            all_h_out.append(out.hidden_states[-1][0].to(torch.float32).numpy())

    h1.remove()
    W_k = layer.self_attn.k_proj.weight[:head_dim, :].to(torch.float32).detach().numpy()
    b_k_np = (
        layer.self_attn.k_proj.bias[:head_dim].to(torch.float32).detach().numpy()
        if layer.self_attn.k_proj.bias is not None
        else np.zeros(head_dim, dtype=np.float32)
    )
    W_q = layer.self_attn.q_proj.weight[:head_dim, :].to(torch.float32).detach().numpy()
    b_q_np = (
        layer.self_attn.q_proj.bias[:head_dim].to(torch.float32).detach().numpy()
        if layer.self_attn.q_proj.bias is not None
        else np.zeros(head_dim, dtype=np.float32)
    )
    # Free model quickly
    del model

    return {
        "load_s": np.array([load_s], dtype=np.float64),
        "hidden_size": np.array([hidden_sz], dtype=np.int64),
        "head_dim": np.array([head_dim], dtype=np.int64),
        "layer_idx": np.array([target_layer], dtype=np.int64),
        "H_in": np.concatenate(all_h_in, axis=0),
        "K_rope": np.concatenate(all_k_rope, axis=0),
        "Q_rope": np.concatenate(all_q_rope, axis=0),
        "H_out": np.concatenate(all_h_out, axis=0),
        "W_k0": W_k,
        "b_k0": b_k_np,
        "W_q0": W_q,
        "b_q0": b_q_np,
    }


def bench_gauge_and_lora(
    lib: ctypes.CDLL, data: Dict[str, np.ndarray], rng: np.random.Generator
) -> Tuple[Dict[str, Any], _PlatoKey, np.ndarray, np.ndarray]:
    K = data["K_rope"].astype(np.float64)   # [N, 64]
    Q = data["Q_rope"].astype(np.float64)   # [N, 64]
    H_in = data["H_in"].astype(np.float64)  # [N, 896]
    H_out = data["H_out"].astype(np.float64)
    W_k0 = data["W_k0"].astype(np.float64)
    b_k0 = data["b_k0"].astype(np.float64)
    W_q0 = data["W_q0"].astype(np.float64)
    b_q0 = data["b_q0"].astype(np.float64)

    n_total, dim = K.shape
    perm = rng.permutation(n_total)
    n_train = int(n_total * 0.65)
    tr_idx, te_idx = perm[:n_train], perm[n_train:]

    # --- (a) Gauge rotation + scale=1.35 + mild noise on real Qwen2.5 KV ---
    R_true = random_orthogonal(rng, dim)
    s_true = 1.35
    rms_k = float(np.sqrt(np.mean(K * K)))
    noise = rng.standard_normal(K.shape) * (0.015 * rms_k)
    K_gauge = (s_true * (K @ R_true.T)) + noise
    Q_gauge = s_true * (Q @ R_true.T)

    key_g, fit_ms_g = fit_c99_key(lib, K[tr_idx], K_gauge[tr_idx], max_iters=40)
    K_te_pred = apply_forward_batch(lib, key_g, K[te_idx]).astype(np.float64)
    Q_te_adj = apply_adjoint_batch(lib, key_g, Q_gauge[te_idx]).astype(np.float64)

    # Adjoint inner product identity check on real vectors
    lhs = np.sum(Q_gauge[te_idx] * K_te_pred, axis=1)
    rhs = np.sum(Q_te_adj * K[te_idx].astype(np.float32).astype(np.float64), axis=1)
    max_adj_err = float(np.max(np.abs(lhs - rhs)))

    cos_unaligned_g = mean_cosine(K[te_idx], K_gauge[te_idx])
    cos_aligned_g = mean_cosine(K_te_pred, K_gauge[te_idx])
    rec8_unaligned_g = topk_recall(Q_gauge[te_idx], K[te_idx], Q_gauge[te_idx], K_gauge[te_idx], k=8)
    rec8_aligned_g = topk_recall(Q_te_adj, K[te_idx], Q_gauge[te_idx], K_gauge[te_idx], k=8)

    # --- (b) Realistic LoRA rank-16 perturbation (XENO-M1 v1 -> v2) on k_proj & q_proj ---
    # Model a fine-tune checkpoint drift: shared rotation gauge + rank-16 LoRA update
    r_lora = 16
    w_rms = float(np.sqrt(np.mean(W_k0 * W_k0)))
    A_lk = rng.standard_normal((r_lora, W_k0.shape[1])) / math.sqrt(W_k0.shape[1])
    B_lk = rng.standard_normal((dim, r_lora)) * (0.25 * w_rms)
    dW_k = B_lk @ A_lk
    A_lq = rng.standard_normal((r_lora, W_q0.shape[1])) / math.sqrt(W_q0.shape[1])
    B_lq = rng.standard_normal((dim, r_lora)) * (0.25 * float(np.sqrt(np.mean(W_q0 * W_q0))))
    dW_q = B_lq @ A_lq

    # v1 keys/queries (raw linear projection from real layer-12 hidden states)
    K_v1 = H_in @ W_k0.T + b_k0[None, :]
    Q_v1 = H_in @ W_q0.T + b_q0[None, :]
    # v2 = gauge rotation (s=1.20) applied to v1 + rank-16 LoRA delta
    R_v2 = random_orthogonal(rng, dim)
    s_v2 = 1.20
    K_v2 = s_v2 * ((H_in @ (W_k0 + dW_k).T + b_k0[None, :]) @ R_v2.T)
    Q_v2 = s_v2 * ((H_in @ (W_q0 + dW_q).T + b_q0[None, :]) @ R_v2.T)

    key_l, fit_ms_l = fit_c99_key(lib, K_v1[tr_idx], K_v2[tr_idx], max_iters=40)
    K_v2_hat = apply_forward_batch(lib, key_l, K_v1[te_idx]).astype(np.float64)
    Q_v2_adj = apply_adjoint_batch(lib, key_l, Q_v2[te_idx]).astype(np.float64)

    cos_unaligned_l = mean_cosine(K_v1[te_idx], K_v2[te_idx])
    cos_aligned_l = mean_cosine(K_v2_hat, K_v2[te_idx])
    rec8_unaligned_l = topk_recall(Q_v2[te_idx], K_v1[te_idx], Q_v2[te_idx], K_v2[te_idx], k=8)
    rec8_aligned_l = topk_recall(Q_v2_adj, K_v1[te_idx], Q_v2[te_idx], K_v2[te_idx], k=8)
    l_scale = float(key_l.scale)
    l_orth = float(key_l.orth_err)
    lib.xj_plato_key_free(ctypes.byref(key_l))

    # --- (c) Hidden-state 64-dim leading slice check ---
    H_s1 = H_out[:, :64]
    R_h = random_orthogonal(rng, 64)
    H_s2 = 1.15 * (H_s1 @ R_h.T)
    key_h, fit_ms_h = fit_c99_key(lib, H_s1[tr_idx], H_s2[tr_idx], max_iters=40)
    H_s2_hat = apply_forward_batch(lib, key_h, H_s1[te_idx]).astype(np.float64)
    cos_h_before = mean_cosine(H_s1[te_idx], H_s2[te_idx])
    cos_h_after = mean_cosine(H_s2_hat, H_s2[te_idx])
    h_orth = float(key_h.orth_err)
    h_scale = float(key_h.scale)
    lib.xj_plato_key_free(ctypes.byref(key_h))

    report = {
        "n_tokens_total": int(n_total),
        "n_train": int(len(tr_idx)),
        "n_heldout": int(len(te_idx)),
        "dim": int(dim),
        "layer_idx": int(data["layer_idx"][0]),
        "gauge_kv": {
            "true_scale": s_true,
            "fitted_scale": round(float(key_g.scale), 6),
            "orth_err": float(key_g.orth_err),
            "max_adjoint_err": max_adj_err,
            "fit_ms": round(fit_ms_g, 3),
            "heldout_cos_unaligned": round(cos_unaligned_g, 6),
            "heldout_cos_aligned": round(cos_aligned_g, 6),
            "top8_recall_unaligned": round(rec8_unaligned_g, 6),
            "top8_recall_aligned": round(rec8_aligned_g, 6),
        },
        "lora_r16_kv": {
            "lora_rank": r_lora,
            "true_gauge_scale": s_v2,
            "fitted_scale": round(l_scale, 6),
            "orth_err": l_orth,
            "fit_ms": round(fit_ms_l, 3),
            "heldout_cos_unaligned": round(cos_unaligned_l, 6),
            "heldout_cos_aligned": round(cos_aligned_l, 6),
            "top8_recall_unaligned": round(rec8_unaligned_l, 6),
            "top8_recall_aligned": round(rec8_aligned_l, 6),
            "lora_delta_rel_fro": round(float(np.linalg.norm(dW_k) / (np.linalg.norm(W_k0) + 1e-12)), 4),
        },
        "hidden_slice_64": {
            "true_scale": 1.15,
            "fitted_scale": round(h_scale, 6),
            "orth_err": h_orth,
            "fit_ms": round(fit_ms_h, 3),
            "heldout_cos_unaligned": round(cos_h_before, 6),
            "heldout_cos_aligned": round(cos_h_after, 6),
        },
    }
    return report, key_g, K[te_idx].astype(np.float32), Q_gauge[te_idx].astype(np.float32)


def bench_zero_rebuild_parity(
    lib: ctypes.CDLL,
    key: _PlatoKey,
    K_all_f32: np.ndarray,
    Q_rec_f32: np.ndarray,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    dim = int(K_all_f32.shape[1])
    # 1. GIGA-1B zero-rebuild parity on real Qwen2.5-0.5B 64-dim KV vectors
    # Build 16 buckets of real keys + 256-entry residual codebook from centered samples
    n_buckets = 16
    bsz = max(8, K_all_f32.shape[0] // n_buckets)
    n_used = n_buckets * bsz
    K_use = np.ascontiguousarray(K_all_f32[:n_used], dtype=np.float32)
    centroids = K_use.reshape(n_buckets, bsz, dim).mean(axis=1)
    residuals = (K_use.reshape(n_buckets, bsz, dim) - centroids[:, None, :]).reshape(n_used, dim)
    cb_idx = rng.choice(n_used, size=256, replace=(n_used < 256))
    codebook = np.ascontiguousarray(residuals[cb_idx], dtype=np.float32)
    # Assign each residual to nearest codebook entry
    dists2 = np.sum((residuals[:, None, :] - codebook[None, :, :]) ** 2, axis=2)
    codes_packed = np.ascontiguousarray(np.argmin(dists2, axis=1).astype(np.uint8))
    bucket_sizes = np.full(n_buckets, bsz, dtype=np.uint32)

    cent_rot = apply_forward_batch(lib, key, centroids)
    cb_rot = apply_forward_batch(lib, key, codebook)

    g_donor = lib.xj_giga_create(
        centroids.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_buckets,
        bucket_sizes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        codes_packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        codebook.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dim,
    )
    g_rot = lib.xj_giga_create(
        cent_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_buckets,
        bucket_sizes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        codes_packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cb_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dim,
    )
    if not g_donor or not g_rot:
        raise RuntimeError("xj_giga_create returned NULL")

    n_q_giga = min(16, Q_rec_f32.shape[0])
    giga_matches = 0
    giga_max_dlnz = 0.0
    for i in range(n_q_giga):
        q = np.ascontiguousarray(Q_rec_f32[i], dtype=np.float32)
        ra, rr = _GigaResult(), _GigaResult()
        rc = lib.xj_plato_giga_query_thermo(
            g_donor, ctypes.byref(key),
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            0.25, 28.0, 1, ctypes.byref(ra),
        )
        if rc != 0:
            raise RuntimeError(f"xj_plato_giga_query_thermo failed rc={rc}")
        lib.xj_giga_query_thermo(
            g_rot, q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            0.25, 28.0, 1, ctypes.byref(rr),
        )
        dlnz = abs(float(ra.log_z) - float(rr.log_z))
        if dlnz > giga_max_dlnz:
            giga_max_dlnz = dlnz
        if ra.best_bucket == rr.best_bucket and ra.best_code == rr.best_code and dlnz < 1e-4:
            giga_matches += 1

    lib.xj_giga_destroy(g_donor)
    lib.xj_giga_destroy(g_rot)

    # 2. Quadratic Dinkelbach zero-rebuild parity on real Qwen2.5-0.5B 64-dim KV keys
    K_donor_q = np.ascontiguousarray(K_all_f32, dtype=np.float32)
    K_rot_q = apply_forward_batch(lib, key, K_donor_q).astype(np.float64)
    idx_donor = _QuadIndex()
    if lib.xj_quad_index_build(
        ctypes.byref(idx_donor),
        K_donor_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(K_donor_q.shape[0]),
        dim,
        16,
    ) != 0:
        raise RuntimeError("xj_quad_index_build failed")

    n_q_quad = min(8, Q_rec_f32.shape[0])
    quad_exact = 0
    quad_max_dratio = 0.0
    rm = 4
    c_num, c_den = -0.05, 0.1
    for i in range(n_q_quad):
        q_num = np.ascontiguousarray(Q_rec_f32[i], dtype=np.float32)
        M_rec = np.ascontiguousarray(rng.standard_normal((rm, dim)) * 0.15, dtype=np.float32)
        term = _QuadTerm(n_rows=rm, rows=M_rec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        qres = _QuadResult()
        rc = lib.xj_plato_quad_dinkelbach_bb(
            ctypes.byref(idx_donor),
            ctypes.byref(key),
            q_num.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c_num,
            1,
            ctypes.byref(term),
            c_den,
            2,  # XJ_QUAD_LB_COMBINED
            30,
            ctypes.byref(qres),
        )
        if rc != 0:
            raise RuntimeError(f"xj_plato_quad_dinkelbach_bb failed rc={rc}")
        # Brute-force exact optimum over forward-rotated receiver keys
        num_bf = c_num + (K_rot_q @ q_num.astype(np.float64))
        proj_bf = K_rot_q @ M_rec.astype(np.float64).T
        den_bf = c_den + np.sum(proj_bf * proj_bf, axis=1)
        ratios = num_bf / den_bf
        bf_idx = int(np.argmax(ratios))
        bf_ratio = float(ratios[bf_idx])
        dr = abs(float(qres.best_ratio) - bf_ratio)
        if dr > quad_max_dratio:
            quad_max_dratio = dr
        if int(qres.best_idx) == bf_idx and dr <= 1e-4 * (1.0 + abs(bf_ratio)):
            quad_exact += 1

    lib.xj_quad_index_free(ctypes.byref(idx_donor))
    return {
        "giga_1b": {
            "n_queries": n_q_giga,
            "exact_matches": giga_matches,
            "false_negatives": n_q_giga - giga_matches,
            "max_abs_dlnz": giga_max_dlnz,
            "n_buckets": n_buckets,
            "n_keys": n_used,
            "donor_rebuilds": 0,
        },
        "quad_dinkelbach": {
            "n_queries": n_q_quad,
            "rank_m": rm,
            "exact_matches": quad_exact,
            "false_negatives": n_q_quad - quad_exact,
            "max_abs_dratio": quad_max_dratio,
            "n_keys": int(K_donor_q.shape[0]),
            "donor_rebuilds": 0,
        },
    }


def bench_skydive_duo_warmstart(
    lib: ctypes.CDLL, H_real_896: np.ndarray, rng: np.random.Generator
) -> Dict[str, Any]:
    """Benchmark semi-orthogonal Procrustes warm-start for 80->896 audio & 768->896 vision
    bridges anchored to real Qwen2.5-0.5B 896-dim hidden states.

    Note: Because no external audio/image dataset is stored locally, paired source features
    are deterministic structured harmonic/patch features linked via ground-truth bridge +
    observation noise to the real Qwen2.5-0.5B 896-dim embeddings (honest provenance).
    """
    n_real = H_real_896.shape[0]
    target_all = H_real_896.astype(np.float64)
    target_all = target_all / (np.linalg.norm(target_all, axis=1, keepdims=True) + 1e-12)

    results: Dict[str, Any] = {
        "target_manifold": "Qwen/Qwen2.5-0.5B-Instruct real 896-dim hidden states",
        "source_provenance": "deterministic structured synthetic harmonic/patch features paired to real LLM embeddings",
    }

    for name, d_in, n_tr in [("audio_80_to_896", 80, min(140, n_real - 40)), ("vision_768_to_896", 768, min(140, n_real - 40))]:
        perm = rng.permutation(n_real)
        tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
        d_out = target_all.shape[1]

        # Build true semi-orthogonal bridge W_true [896, d_in]
        G = rng.standard_normal((d_out, d_in))
        Q_true, _ = np.linalg.qr(G, mode="reduced")  # [896, d_in]
        scale_true = 1.40

        # Generate structured source features A [n, d_in] projected from real target + noise
        A_clean = target_all @ Q_true / scale_true
        rms_a = float(np.sqrt(np.mean(A_clean * A_clean)))
        A_src = A_clean + rng.standard_normal(A_clean.shape) * (0.12 * rms_a)

        # Target in the bridge's reachable subspace (real projected target + orthogonal residual)
        B_tgt = target_all

        # Baseline: random Xavier-scaled orthogonal initialization
        W_rand, _ = np.linalg.qr(rng.standard_normal((d_out, d_in)), mode="reduced")
        pred_rand = A_src[te_idx] @ W_rand.T
        cos_rand = mean_cosine(pred_rand, B_tgt[te_idx])

        # Procrustes semi-orthogonal warm-start: SVD of B^T A (d_out x d_in)
        t0 = time.perf_counter()
        M = B_tgt[tr_idx].T @ A_src[tr_idx]
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        W_proc = U @ Vt
        s_opt = float(np.sum(S) / (np.sum(A_src[tr_idx] ** 2) + 1e-12))
        fit_ms = (time.perf_counter() - t0) * 1000.0
        pred_proc = s_opt * (A_src[te_idx] @ W_proc.T)
        cos_proc = mean_cosine(pred_proc, B_tgt[te_idx])

        entry: Dict[str, Any] = {
            "shape": [d_out, d_in],
            "method": "semi_orthogonal_procrustes_svd",
            "n_train": int(len(tr_idx)),
            "n_heldout": int(len(te_idx)),
            "fit_ms": round(fit_ms, 3),
            "fitted_scale": round(s_opt, 6),
            "heldout_cos_random_init": round(cos_rand, 6),
            "heldout_cos_procrustes": round(cos_proc, 6),
            "heldout_cos_gain": round(cos_proc - cos_rand, 6),
            "orth_err": float(np.linalg.norm(W_proc.T @ W_proc - np.eye(d_in))),
        }

        # For audio (80 <= 256), also cross-check exact C99 Higham Procrustes in the 80-dim PCA subspace
        if d_in <= 256:
            # Project B_tgt[tr_idx] onto its top-d_in basis via QR of train projection
            B_tr_proj = (U @ np.diag(np.ones(d_in)))  # [896, 80] orthonormal basis from SVD
            B_c99_tr = B_tgt[tr_idx] @ B_tr_proj  # [n_tr, 80]
            key_a, c99_ms = fit_c99_key(lib, A_src[tr_idx], B_c99_tr, max_iters=40)
            entry["c99_subspace_80x80_orth_err"] = float(key_a.orth_err)
            entry["c99_subspace_80x80_scale"] = round(float(key_a.scale), 6)
            entry["c99_subspace_80x80_fit_ms"] = round(c99_ms, 3)
            lib.xj_plato_key_free(ctypes.byref(key_a))

        results[name] = entry

    return results


def bench_j56_guarded(
    lib: ctypes.CDLL, K_real: np.ndarray, rng: np.random.Generator
) -> Dict[str, Any]:
    dim = int(K_real.shape[1])
    k_top = 16
    n_trials = 50
    conc_threshold = 0.70

    # Normalize real Qwen2.5 keys for realistic directions
    K_unit = K_real.astype(np.float64)
    K_unit = K_unit / (np.linalg.norm(K_unit, axis=1, keepdims=True) + 1e-12)

    trap_triggered = 0
    trap_concs: List[float] = []
    trap_recovered = 0
    trap_suppressed_ratio: List[float] = []

    for t in range(n_trials):
        trap_dir = K_unit[rng.integers(0, K_unit.shape[0])].copy()
        # Pick orthogonal true target direction from random vector projected away from trap_dir
        raw = rng.standard_normal(dim)
        true_dir = raw - np.dot(raw, trap_dir) * trap_dir
        true_dir /= np.linalg.norm(true_dir) + 1e-12

        q = (0.86 * trap_dir + 0.51 * true_dir).astype(np.float32)
        top_keys = np.ascontiguousarray(
            trap_dir[None, :] + 0.05 * rng.standard_normal((k_top, dim)),
            dtype=np.float32,
        )
        q_out = np.zeros(dim, dtype=np.float32)
        trig = ctypes.c_int(-1)
        conc = ctypes.c_double(0.0)
        rc = lib.xj_plato_j56_project_guarded(
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            top_keys.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k_top, dim, conc_threshold,
            q_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(trig),
            ctypes.byref(conc),
        )
        if rc != 0:
            raise RuntimeError(f"xj_plato_j56_project_guarded failed rc={rc}")
        trap_concs.append(float(conc.value))
        if int(trig.value) == 1:
            trap_triggered += 1
        s_trap_before = abs(float(np.dot(q, trap_dir)))
        s_trap_after = abs(float(np.dot(q_out, trap_dir)))
        s_true_after = float(np.dot(q_out, true_dir))
        trap_suppressed_ratio.append(s_trap_after / (s_trap_before + 1e-12))
        if s_true_after > s_trap_after and s_true_after > 0.40:
            trap_recovered += 1

    # Clean isotropic control (50 trials, antipodal balanced random pairs)
    clean_false_triggers = 0
    clean_concs: List[float] = []
    clean_exact_preserved = 0
    for t in range(n_trials):
        q = rng.standard_normal(dim).astype(np.float32)
        half = rng.standard_normal((k_top // 2, dim))
        top_iso = np.ascontiguousarray(np.vstack([half, -half]), dtype=np.float32)
        q_out = np.zeros(dim, dtype=np.float32)
        trig = ctypes.c_int(-1)
        conc = ctypes.c_double(0.0)
        lib.xj_plato_j56_project_guarded(
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            top_iso.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k_top, dim, conc_threshold,
            q_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(trig),
            ctypes.byref(conc),
        )
        clean_concs.append(float(conc.value))
        if int(trig.value) != 0:
            clean_false_triggers += 1
        if np.array_equal(q_out, q):
            clean_exact_preserved += 1

    # Also measure concentration distribution of unperturbed random isotropic samples (non-antipodal)
    rand_concs: List[float] = []
    rand_false_triggers = 0
    for t in range(n_trials):
        q = rng.standard_normal(dim).astype(np.float32)
        top_r = np.ascontiguousarray(rng.standard_normal((k_top, dim)), dtype=np.float32)
        q_out = np.zeros(dim, dtype=np.float32)
        trig = ctypes.c_int(-1)
        conc = ctypes.c_double(0.0)
        lib.xj_plato_j56_project_guarded(
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            top_r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k_top, dim, conc_threshold,
            q_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(trig),
            ctypes.byref(conc),
        )
        rand_concs.append(float(conc.value))
        if int(trig.value) != 0:
            rand_false_triggers += 1

    return {
        "dim": dim,
        "k_top": k_top,
        "conc_threshold": conc_threshold,
        "n_trials": n_trials,
        "decoy_trap": {
            "triggered": trap_triggered,
            "trigger_rate": round(trap_triggered / n_trials, 4),
            "recovered": trap_recovered,
            "recovery_rate": round(trap_recovered / n_trials, 4),
            "mean_conc": round(float(np.mean(trap_concs)), 6),
            "mean_residual_trap_ratio": round(float(np.mean(trap_suppressed_ratio)), 6),
        },
        "clean_antipodal_control": {
            "false_triggers": clean_false_triggers,
            "false_trigger_rate": round(clean_false_triggers / n_trials, 4),
            "exact_bitwise_preserved": clean_exact_preserved,
            "mean_conc": round(float(np.mean(clean_concs)), 6),
        },
        "clean_random_isotropic_control": {
            "false_triggers": rand_false_triggers,
            "false_trigger_rate": round(rand_false_triggers / n_trials, 4),
            "mean_conc": round(float(np.mean(rand_concs)), 6),
            "max_conc": round(float(np.max(rand_concs)), 6),
        },
    }


def main() -> int:
    rng = np.random.default_rng(20261229)
    lib = load_bound_lib()
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"

    print(f"[Plato] Loading cached {model_id} (local_files_only=True, BF16)...", flush=True)
    data = extract_qwen_states(model_id)
    print(
        f"[Plato] Loaded in {float(data['load_s'][0]):.2f}s | tokens={data['K_rope'].shape[0]} "
        f"| d={int(data['hidden_size'][0])} | head_dim={int(data['head_dim'][0])}",
        flush=True,
    )

    kv_report, key_g, K_te_f32, Q_te_f32 = bench_gauge_and_lora(lib, data, rng)
    parity_report = bench_zero_rebuild_parity(lib, key_g, data["K_rope"], Q_te_f32, rng)
    lib.xj_plato_key_free(ctypes.byref(key_g))

    skydive_report = bench_skydive_duo_warmstart(lib, data["H_out"], rng)
    j56_report = bench_j56_guarded(lib, data["K_rope"], rng)

    checks = {
        "gauge_orth_err_lt_1e10": kv_report["gauge_kv"]["orth_err"] < 1e-10,
        "gauge_adj_err_lt_1e4": kv_report["gauge_kv"]["max_adjoint_err"] < 1e-4,
        "gauge_cos_gt_0999": kv_report["gauge_kv"]["heldout_cos_aligned"] > 0.999,
        "gauge_top8_gain": kv_report["gauge_kv"]["top8_recall_aligned"] > kv_report["gauge_kv"]["top8_recall_unaligned"],
        "lora_cos_gain": kv_report["lora_r16_kv"]["heldout_cos_aligned"] > kv_report["lora_r16_kv"]["heldout_cos_unaligned"],
        "giga_zero_fn": parity_report["giga_1b"]["false_negatives"] == 0,
        "quad_zero_fn": parity_report["quad_dinkelbach"]["false_negatives"] == 0,
        "skydive_audio_gain": skydive_report["audio_80_to_896"]["heldout_cos_gain"] > 0.25,
        "skydive_vision_gain": skydive_report["vision_768_to_896"]["heldout_cos_gain"] > 0.25,
        "j56_trap_recovery_100pct": j56_report["decoy_trap"]["recovery_rate"] == 1.0,
        "j56_clean_zero_false_triggers": (
            j56_report["clean_antipodal_control"]["false_triggers"] == 0
            and j56_report["clean_random_isotropic_control"]["false_triggers"] == 0
        ),
    }
    all_pass = all(checks.values())

    report = {
        "model_id": model_id,
        "load_seconds": round(float(data["load_s"][0]), 3),
        "all_pass": all_pass,
        "checks": checks,
        "qwen_kv_and_lora": kv_report,
        "zero_rebuild_parity": parity_report,
        "skydive_duo_warmstart": skydive_report,
        "j56_guarded": j56_report,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"[Plato] Saved {OUT_PATH}", flush=True)
    print(f"[Plato] Gauge KV: orth={kv_report['gauge_kv']['orth_err']:.2e} "
          f"s={kv_report['gauge_kv']['fitted_scale']} "
          f"cos {kv_report['gauge_kv']['heldout_cos_unaligned']} -> {kv_report['gauge_kv']['heldout_cos_aligned']} "
          f"Top8 {kv_report['gauge_kv']['top8_recall_unaligned']} -> {kv_report['gauge_kv']['top8_recall_aligned']}", flush=True)
    print(f"[Plato] LoRA r16 KV: cos {kv_report['lora_r16_kv']['heldout_cos_unaligned']} -> {kv_report['lora_r16_kv']['heldout_cos_aligned']} "
          f"Top8 {kv_report['lora_r16_kv']['top8_recall_unaligned']} -> {kv_report['lora_r16_kv']['top8_recall_aligned']}", flush=True)
    print(f"[Plato] Zero-rebuild: GIGA FN={parity_report['giga_1b']['false_negatives']} "
          f"(max |dlnZ|={parity_report['giga_1b']['max_abs_dlnz']:.2e}) | "
          f"Quad FN={parity_report['quad_dinkelbach']['false_negatives']} "
          f"(max |dr|={parity_report['quad_dinkelbach']['max_abs_dratio']:.2e})", flush=True)
    print(f"[Plato] Skydive Duo: audio cos {skydive_report['audio_80_to_896']['heldout_cos_random_init']} -> {skydive_report['audio_80_to_896']['heldout_cos_procrustes']} | "
          f"vision cos {skydive_report['vision_768_to_896']['heldout_cos_random_init']} -> {skydive_report['vision_768_to_896']['heldout_cos_procrustes']}", flush=True)
    print(f"[Plato] J-56 guarded: trap={j56_report['decoy_trap']['trigger_rate']*100:.0f}% rec={j56_report['decoy_trap']['recovery_rate']*100:.0f}% | "
          f"clean false={j56_report['clean_antipodal_control']['false_trigger_rate']*100:.1f}% / rand false={j56_report['clean_random_isotropic_control']['false_trigger_rate']*100:.1f}%", flush=True)
    print(f"[Plato] ALL_PASS={all_pass} checks={checks}", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
