"""xeno_receipt_triton.py — Lazy Triton BF16 Epilogue Receipt Wrapper.

On GPU systems with Triton + CUDA installed, provides a `@triton.jit` exact
BF16 -> F_{2^61-1} reduction kernel stub paired with `BF16ReceiptVerifier`.
On CPU-only environments (no Triton/CUDA), NEVER fakes GPU execution — reports
`triton_runtime = "unverified_no_gpu"` honestly. MIT License.
"""
from __future__ import annotations

from typing import Any, Dict

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore
    import torch

    HAS_TRITON = bool(torch.cuda.is_available())
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def triton_status() -> Dict[str, Any]:
    if not HAS_TRITON:
        return {
            "triton_available": False,
            "cuda_available": False,
            "triton_runtime": "unverified_no_gpu",
            "note": "Triton/CUDA not present on this host; GPU kernel compilation & execution are intentionally marked unverified.",
        }
    return {
        "triton_available": True,
        "cuda_available": True,
        "triton_runtime": "available",
        "triton_version": getattr(triton, "__version__", "unknown"),
    }


if HAS_TRITON:
    @triton.jit
    def bf16_exact_row_dot_m61_kernel(
        w_ptr, x_ptr, y_ptr,
        cols,
        BLOCK_C: tl.constexpr,
    ):
        """Placeholder exact-witness epilogue kernel (requires GPU verification)."""
        row = tl.program_id(0)
        acc = tl.zeros((), dtype=tl.int64)
        p = (1 << 61) - 1
        for off in range(0, cols, BLOCK_C):
            c = off + tl.arange(0, BLOCK_C)
            mask = c < cols
            wb = tl.load(w_ptr + row * cols + c, mask=mask, other=0).to(tl.uint16)
            xb = tl.load(x_ptr + c, mask=mask, other=0).to(tl.uint16)
            # Note: full 128-bit modular mul/reduce requires PTX mul.hi.u64 helper on GPU.
            acc = (acc + tl.sum((wb.to(tl.int64) * xb.to(tl.int64)) % p)) % p
        tl.store(y_ptr + row, acc)


def run_triton_bf16_receipt(*args, **kwargs) -> Dict[str, Any]:
    st = triton_status()
    if not HAS_TRITON:
        raise RuntimeError(
            "Triton GPU runtime unavailable (triton_runtime=unverified_no_gpu). "
            "Use python/xeno_receipt_torch.py on CPU."
        )
    return st
