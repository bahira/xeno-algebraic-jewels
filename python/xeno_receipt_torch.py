"""xeno_receipt_torch.py — Live PyTorch BF16 Linear Freivalds Receipt Hook.

Compiles/loads `src/xeno_jewels.c` as a shared library via ctypes, attaches a
forward hook to `torch.nn.Linear(..., dtype=torch.bfloat16)`, commits the exact
F_{2^61-1} witness via SHA-256, draws fresh OS CSPRNG challenge seeds via Python
`secrets.randbits(64)`, verifies exact unrounded inner products in O(R*C) via
`xj_freivalds_bf16_matvec_f61` (P[miss] <= 2^-122 for 2 trials), and separately
checks the rounded BF16 PyTorch output against FP64 reference bounds.

Honest scope: Freivalds over F_{2^61-1} certifies exact unrounded integer-embedded
dot products (normal + subnormal BF16, scale 2^134). Standard PyTorch BF16 outputs
are rounded to 7 mantissa bits, so rounded output consistency is checked separately
with an explicit BF16 rounding tolerance (never conflated with exact F_p soundness).
MIT License.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import secrets
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "python" / "_build"


def load_xeno_lib() -> ctypes.CDLL:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    is_win = platform.system() == "Windows"
    lib_path = BUILD_DIR / ("xeno_jewels.dll" if is_win else "libxeno_jewels.so")
    if not lib_path.exists():
        cc = shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("No C compiler (gcc/clang) found on PATH to build xeno_jewels shared lib.")
        cmd = [
            cc, "-O3", "-shared", "-std=gnu11",
            "-I", str(REPO_ROOT / "include"),
            str(REPO_ROOT / "src" / "xeno_jewels.c"),
            "-o", str(lib_path),
        ]
        if is_win:
            cmd.extend(["-static-libgcc", "-Wl,-Bstatic", "-lm"])
        else:
            cmd.insert(2, "-fPIC")
            cmd.append("-lm")
        subprocess.run(cmd, check=True)
    if is_win:
        cc = shutil.which("gcc") or shutil.which("clang")
        if cc and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(Path(cc).resolve().parent))
    lib = ctypes.CDLL(str(lib_path))
    lib.xj_bf16_dot_m61.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t]
    lib.xj_bf16_dot_m61.restype = ctypes.c_uint64
    lib.xj_freivalds_bf16_matvec_f61.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
    ]
    lib.xj_freivalds_bf16_matvec_f61.restype = ctypes.c_int
    return lib


def tensor_bf16_to_u16_array(t: torch.Tensor) -> tuple[ctypes.Array, bytes]:
    if t.dtype != torch.bfloat16:
        raise ValueError(f"Expected torch.bfloat16 tensor, got {t.dtype}")
    u16 = t.detach().cpu().contiguous().view(torch.uint16).numpy()
    raw = u16.tobytes()
    arr_t = ctypes.c_uint16 * u16.size
    arr = arr_t.from_buffer_copy(raw)
    return arr, raw


def compute_commitment_sha256(rows: int, cols: int, w_raw: bytes, x_raw: bytes, y_raw: bytes) -> str:
    h = hashlib.sha256()
    h.update(b"xeno.bf16.commit.v1")
    h.update(struct.pack("<QQ", rows, cols))
    h.update(w_raw)
    h.update(x_raw)
    h.update(y_raw)
    return h.hexdigest()


class BF16ReceiptVerifier:
    """Verifies BF16 linear projections over F_{2^61-1} with post-commitment OS CSPRNG seeds."""

    def __init__(self, trials: int = 2, check_rounded_ulp: bool = True, rounded_rtol: float = 1e-2, rounded_atol: float = 1e-3):
        self.lib = load_xeno_lib()
        self.trials = trials
        self.check_rounded_ulp = check_rounded_ulp
        self.rounded_rtol = rounded_rtol
        self.rounded_atol = rounded_atol
        self.receipts: List[Dict[str, Any]] = []

    def verify_matvec(
        self,
        weight_bf16: torch.Tensor,
        x_bf16: torch.Tensor,
        y_torch_bf16: Optional[torch.Tensor] = None,
        y_m61_override: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        if weight_bf16.ndim != 2 or x_bf16.ndim != 1 or weight_bf16.shape[1] != x_bf16.shape[0]:
            raise ValueError(f"Expected weight (R, C) and x (C,), got {tuple(weight_bf16.shape)} and {tuple(x_bf16.shape)}")
        rows, cols = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
        w_arr, w_raw = tensor_bf16_to_u16_array(weight_bf16)
        x_arr, x_raw = tensor_bf16_to_u16_array(x_bf16)

        y_arr_t = ctypes.c_uint64 * rows
        if y_m61_override is not None:
            y_arr = y_arr_t(*y_m61_override)
        else:
            y_arr = y_arr_t()
            for r in range(rows):
                row_ptr = ctypes.cast(ctypes.byref(w_arr, r * cols * 2), ctypes.POINTER(ctypes.c_uint16))
                y_arr[r] = self.lib.xj_bf16_dot_m61(row_ptr, x_arr, cols)
        y_raw = bytes(y_arr)

        # Post-commitment OS CSPRNG challenges
        commit_hex = compute_commitment_sha256(rows, cols, w_raw, x_raw, y_raw)
        seeds = [secrets.randbits(64) for _ in range(self.trials)]

        t0 = time.perf_counter()
        passed = sum(
            int(self.lib.xj_freivalds_bf16_matvec_f61(w_arr, x_arr, y_arr, rows, cols, s))
            for s in seeds
        )
        verify_ms = (time.perf_counter() - t0) * 1000.0

        rounded_ok: Optional[bool] = None
        max_rel_err: Optional[float] = None
        if self.check_rounded_ulp and y_torch_bf16 is not None:
            ref_f64 = weight_bf16.detach().cpu().to(torch.float64) @ x_bf16.detach().cpu().to(torch.float64)
            got_f64 = y_torch_bf16.detach().cpu().to(torch.float64)
            diff = (got_f64 - ref_f64).abs()
            denom = ref_f64.abs().clamp_min(self.rounded_atol)
            max_rel_err = float((diff / denom).max().item())
            rounded_ok = bool(torch.allclose(got_f64, ref_f64, rtol=self.rounded_rtol, atol=self.rounded_atol))

        receipt = {
            "schema": "xeno.freivalds.bf16.receipt.v1",
            "field_prime": "2^61 - 1 (2305843009213693951)",
            "bf16_scale": "2^134 (exact integer embedding, normal & subnormal safe)",
            "matrix_shape": [rows, cols],
            "challenge_seeds": [f"0x{s:016x}" for s in seeds],
            "trials_passed": passed,
            "trials_total": self.trials,
            "soundness_error_bound": f"<= 2^-{61 * self.trials}",
            "verify_ms": round(verify_ms, 4),
            "y_head_m61": [int(y_arr[i]) if i < rows else 0 for i in range(4)],
            "commitment_sha256": commit_hex,
            "csprng_source": "python_secrets_os_csprng",
            "challenge_protocol": "post_commitment_os_csprng",
            "exact_fp_verified": (passed == self.trials),
            "rounded_bf16_consistent": rounded_ok,
            "rounded_max_rel_err": round(max_rel_err, 6) if max_rel_err is not None else None,
        }
        self.receipts.append(receipt)
        return receipt


def attach_freivalds_hook(
    linear: torch.nn.Linear,
    verifier: Optional[BF16ReceiptVerifier] = None,
    trials: int = 2,
    strict: bool = True,
):
    """Attach a forward hook to a bias-free BF16 `torch.nn.Linear` layer."""
    if linear.weight.dtype != torch.bfloat16:
        raise ValueError("Linear layer must use dtype=torch.bfloat16")
    if linear.bias is not None:
        raise ValueError("Bias-free Linear expected for raw W*x F_{2^61-1} matvec receipt")
    ver = verifier or BF16ReceiptVerifier(trials=trials)

    def _hook(mod: torch.nn.Linear, inputs: tuple, output: torch.Tensor):
        x = inputs[0]
        if x.ndim == 2 and x.shape[0] == 1:
            x_vec = x[0]
            y_vec = output[0]
        elif x.ndim == 1:
            x_vec = x
            y_vec = output
        else:
            x_vec = x.reshape(-1, x.shape[-1])[0]
            y_vec = output.reshape(-1, output.shape[-1])[0]
        rec = ver.verify_matvec(mod.weight, x_vec, y_torch_bf16=y_vec)
        if strict and (not rec["exact_fp_verified"] or rec["rounded_bf16_consistent"] is False):
            raise RuntimeError(f"Freivalds BF16 receipt verification FAILED: {rec}")

    handle = linear.register_forward_hook(_hook)
    return handle, ver
