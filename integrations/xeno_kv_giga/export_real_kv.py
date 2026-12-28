#!/usr/bin/env python3
"""
Convert real transformer KV-cache NPZ dumps (kv_layer{0,12,23}.npz from XENO-2765)
into a 1-byte residual IVF fixture for xj_giga_create() and save exact FP32 reference.
"""
import struct
import sys
from pathlib import Path
import numpy as np


def kmeans_numpy(X: np.ndarray, k: int, iters: int = 12, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d = X.shape
    idx = rng.choice(n, size=k, replace=False)
    C = X[idx].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        # Compute squared distances cleanly via ||x||^2 + ||c||^2 - 2 x.c
        x2 = np.sum(X * X, axis=1, keepdims=True)
        c2 = np.sum(C * C, axis=1, keepdims=True).T
        dist = x2 + c2 - 2.0 * (X @ C.T)
        labels = np.argmin(dist, axis=1)
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                C[j] = X[mask].mean(axis=0)
    return C.astype(np.float32), labels


def pack_layer(npz_path: Path, n_buckets: int = 64, n_cb: int = 256) -> bytes:
    d = np.load(npz_path)
    Q = d["q"].astype(np.float32)  # (T=2048, Hq=14, D=64)
    K = d["k"].astype(np.float32)  # (T=2048, Hkv=2, D=64)
    T, Hkv, D = K.shape
    Hq = Q.shape[1]
    assert D == 64

    # Pack both KV heads across all T tokens -> N_k = 4096 vectors of dim 64
    K_flat = K.reshape(T * Hkv, D)
    # Use last 32 token queries from all 14 heads -> 448 real queries (GQA mapped to KV head 0/1)
    Q_sel = Q[T - 32:, :, :].reshape(32 * Hq, D)

    centroids, b_assign = kmeans_numpy(K_flat, n_buckets, iters=12, seed=2026)
    residuals = K_flat - centroids[b_assign]
    codebook, c_assign = kmeans_numpy(residuals, n_cb, iters=15, seed=2027)

    # Sort keys by bucket so layout is contiguous for xj_giga_create
    order = np.argsort(b_assign, kind="stable")
    b_sorted = b_assign[order]
    c_sorted = c_assign[order].astype(np.uint8)
    K_orig_sorted = K_flat[order].astype(np.float32)
    b_sizes = np.bincount(b_sorted, minlength=n_buckets).astype(np.uint32)

    buf = bytearray()
    buf += struct.pack("<IIII", n_buckets, D, len(Q_sel), len(K_flat))
    buf += centroids.tobytes()
    buf += codebook.tobytes()
    buf += b_sizes.tobytes()
    buf += c_sorted.tobytes()
    buf += Q_sel.tobytes()
    buf += K_orig_sorted.tobytes()
    return bytes(buf)


def main():
    kv_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\Users\Yuri\Documents\XENO-2765\real-kv-validation")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/real_kv_giga.bin")
    layers = [0, 12, 23]
    out = bytearray(struct.pack("<I", len(layers)))
    for lid in layers:
        p = kv_dir / f"kv_layer{lid}.npz"
        blob = pack_layer(p)
        out += struct.pack("<I", lid)
        out += blob
        print(f"Packed real layer {lid}: {p.name} ({len(blob)} B)")
    out_path.write_bytes(bytes(out))
    print(f"Wrote {out_path} ({len(out)} B)")


if __name__ == "__main__":
    main()
