"""bench_real_mocap.py — Fetch real CMU MoCap .bvh files & benchmark SE(3) MITM vs BF & cKDTree."""
from __future__ import annotations

import csv
import json
import struct
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
REPO_ROOT = HERE.parent.parent
OUT_JSON = REPO_ROOT / "results" / "real_mocap_bench.json"

BVH_BASE = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/"
BVH_CLIPS = [
    "007/07_01.bvh", "007/07_02.bvh", "007/07_03.bvh", "007/07_04.bvh",
    "008/08_01.bvh", "008/08_02.bvh", "008/08_03.bvh",
    "035/35_01.bvh", "035/35_02.bvh", "035/35_03.bvh",
]
# CMU MoCap BVH scale convention: 1 BVH unit ~ 0.056444 m (approx inches*2.22); report explicitly!
CMU_TO_METERS = 0.056444


def axis_quat(axis: str, deg: float) -> np.ndarray:
    half = 0.5 * np.deg2rad(deg)
    c, s = np.cos(half), np.sin(half)
    if axis == "X":
        return np.array([c, s, 0.0, 0.0], dtype=np.float64)
    if axis == "Y":
        return np.array([c, 0.0, s, 0.0], dtype=np.float64)
    return np.array([c, 0.0, 0.0, s], dtype=np.float64)


def q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([
        a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
        a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
        a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
        a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0],
    ], dtype=np.float64)


def q_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def q_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = q[1:]
    uv = np.cross(u, v)
    uuv = np.cross(u, uv)
    return v + 2.0 * (q[0] * uv + uuv)


def parse_bvh_root_se3(text: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    lines = text.splitlines()
    root_channels: List[str] = []
    in_root = False
    motion_idx = -1
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("ROOT "):
            in_root = True
        elif in_root and s.startswith("CHANNELS "):
            parts = s.split()
            n_ch = int(parts[1])
            root_channels = parts[2 : 2 + n_ch]
            in_root = False
        elif s == "MOTION":
            motion_idx = i
            break
    if not root_channels or motion_idx < 0:
        raise ValueError("Invalid BVH header")
    data_start = motion_idx + 3
    poses: List[Tuple[np.ndarray, np.ndarray]] = []
    for ln in lines[data_start:]:
        s = ln.strip()
        if not s:
            continue
        vals = [float(x) for x in s.split()]
        if len(vals) < len(root_channels):
            continue
        t = np.zeros(3, dtype=np.float64)
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for ch, val in zip(root_channels, vals[: len(root_channels)]):
            if ch == "Xposition":
                t[0] = val * CMU_TO_METERS
            elif ch == "Yposition":
                t[1] = val * CMU_TO_METERS
            elif ch == "Zposition":
                t[2] = val * CMU_TO_METERS
            elif ch.endswith("rotation"):
                q = q_mul(q, axis_quat(ch[0], val))
        q /= np.linalg.norm(q)
        poses.append((q, t))
    return poses


def rel_se3(a: Tuple[np.ndarray, np.ndarray], b: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Delta = T_a^{-1} * T_b packed as [qw, qx, qy, qz, tx, ty, tz]."""
    qi = q_conj(a[0])
    dq = q_mul(qi, b[0])
    dq /= np.linalg.norm(dq)
    dt = q_rot(qi, b[1] - a[1])
    return np.array([dq[0], dq[1], dq[2], dq[3], dt[0], dt[1], dt[2]], dtype=np.float64)


def compose_se3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    q = q_mul(a[:4], b[:4])
    q /= np.linalg.norm(q)
    t = a[4:] + q_rot(a[:4], b[4:])
    return np.concatenate([q, t])


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_deltas: List[np.ndarray] = []
    clip_counts = {}
    for rel in BVH_CLIPS:
        local = DATA_DIR / Path(rel).name
        if not local.exists():
            req = urllib.request.Request(BVH_BASE + rel, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                local.write_bytes(resp.read())
        poses = parse_bvh_root_se3(local.read_text(encoding="utf-8", errors="ignore"))
        stride = 15
        cnt = 0
        for k in range(0, len(poses) - stride, 1):
            d = rel_se3(poses[k], poses[k + stride])
            all_deltas.append(d)
            cnt += 1
        clip_counts[rel] = cnt
    print(f"[CMU MoCap] parsed {len(BVH_CLIPS)} real BVH clips -> {len(all_deltas)} real 15-frame SE(3) stride primitives")

    arr = np.vstack(all_deltas)
    # Save compact subsample CSV (for transparency/reproducibility without bloat)
    csv_path = DATA_DIR / "cmu_mocap_se3.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qw", "qx", "qy", "qz", "tx_m", "ty_m", "tz_m"])
        for row in arr[:: max(1, len(arr) // 2500)]:
            w.writerow([f"{v:.6f}" for v in row])

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(arr))
    exe = DATA_DIR / "bench_real_mocap.exe"
    subprocess.run([
        "gcc", "-O3", "-std=gnu11", "-Wall", "-Wextra", "-Werror",
        str(HERE / "bench_real_mocap.c"),
        "-o", str(exe), "-lm",
    ], check=True)

    runs = []
    for N in [256, 512]:
        if 2 * N + 20 > len(arr):
            continue
        A = arr[perm[:N]]
        B = arr[perm[N : 2 * N]]
        # 20 real composed targets (mix of in-distribution composed pairs + held-out real strides)
        Q = []
        for qi in range(20):
            if qi < 10:
                ia = int(rng.integers(0, N))
                ib = int(rng.integers(0, N))
                tgt = compose_se3(A[ia], B[ib])
                if qi % 2 == 1:
                    tgt[:4] = -tgt[:4]  # antipodal -q stress test
                tgt[4:] += rng.normal(0.0, 0.015, size=3)
            else:
                tgt = arr[perm[2 * N + (qi - 10)]].copy()
                if qi % 2 == 1:
                    tgt[:4] = -tgt[:4]
            Q.append(tgt)
        Q_arr = np.vstack(Q)

        bin_p = DATA_DIR / f"mocap_{N}.bin"
        out_p = DATA_DIR / f"mocap_{N}_out.json"
        with bin_p.open("wb") as f:
            f.write(struct.pack("<4i", N, N, 20, 16))
            f.write(A.astype(np.float64).tobytes())
            f.write(B.astype(np.float64).tobytes())
            f.write(Q_arr.astype(np.float64).tobytes())

        subprocess.run([str(exe), str(bin_p), str(out_p)], check=True)
        cres = json.loads(out_p.read_text(encoding="utf-8"))

        # Materialized 7D {+q, -q} cKDTree baseline (measures O(N_A*N_B) RAM + build cost honestly!)
        if N <= 512:
            tb0 = time.perf_counter()
            # Vectorized composition of all N x N poses
            aq = A[:, None, :4]
            at = A[:, None, 4:]
            bq = B[None, :, :4]
            bt = B[None, :, 4:]
            cq = np.empty((N, N, 4), dtype=np.float64)
            cq[..., 0] = aq[..., 0]*bq[..., 0] - aq[..., 1]*bq[..., 1] - aq[..., 2]*bq[..., 2] - aq[..., 3]*bq[..., 3]
            cq[..., 1] = aq[..., 0]*bq[..., 1] + aq[..., 1]*bq[..., 0] + aq[..., 2]*bq[..., 3] - aq[..., 3]*bq[..., 2]
            cq[..., 2] = aq[..., 0]*bq[..., 2] - aq[..., 1]*bq[..., 3] + aq[..., 2]*bq[..., 0] + aq[..., 3]*bq[..., 1]
            cq[..., 3] = aq[..., 0]*bq[..., 3] + aq[..., 1]*bq[..., 2] - aq[..., 2]*bq[..., 1] + aq[..., 3]*bq[..., 0]
            cq /= np.linalg.norm(cq, axis=-1, keepdims=True)
            uv = np.cross(aq[..., 1:], bt)
            uuv = np.cross(aq[..., 1:], uv)
            ct = at + bt + 2.0 * (aq[..., :1] * uv + uuv)
            mat7 = np.concatenate([cq, ct], axis=-1).reshape(-1, 7)
            mat7_dup = np.vstack([mat7, np.hstack([-mat7[:, :4], mat7[:, 4:]])])
            tree = cKDTree(mat7_dup)
            kd_build_ms = (time.perf_counter() - tb0) * 1000.0
            tq0 = time.perf_counter()
            tree.query(Q_arr)
            kd_query_ms = ((time.perf_counter() - tq0) * 1000.0) / 20.0
            kd_ram_mb = mat7_dup.nbytes / (1024.0 * 1024.0)
            cres["kdtree_build_ms"] = round(kd_build_ms, 2)
            cres["kdtree_query_avg_ms"] = round(kd_query_ms, 4)
            cres["kdtree_mat_ram_mb"] = round(kd_ram_mb, 2)
            cres["kdtree_ram_ratio_vs_mitm"] = round((kd_ram_mb * 1024.0) / cres["mitm_ram_kb"], 1)
            cres["kdtree_metric_note"] = "7D Euclidean L2 over materialized {+q,-q} pairs (vs exact L1 chordal+trans in MITM)"
            print(f"  [cKDTree {N}^2] build={kd_build_ms:.1f} ms | q={kd_query_ms:.4f} ms | RAM={kd_ram_mb:.1f} MB ({cres['kdtree_ram_ratio_vs_mitm']}x MITM RAM)")
        runs.append(cres)

    payload = {
        "source": "CMU Graphics Lab Motion Capture Database (via una-dinosauria/cmu-mocap BVH)",
        "clips": list(clip_counts.keys()),
        "total_stride_primitives": len(all_deltas),
        "stride_frames": 15,
        "scale_note": f"1 BVH unit = {CMU_TO_METERS} m (approx CMU convention)",
        "benchmarks": runs,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[JSON] wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
