"""test_torch_hook.py — End-to-end verification of live PyTorch BF16 Freivalds hook."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xeno_receipt_torch import attach_freivalds_hook, BF16ReceiptVerifier
from xeno_receipt_triton import triton_status

OUT_JSON = Path(__file__).resolve().parent.parent / "results" / "torch_hook_bench.json"


def main() -> int:
    torch.manual_seed(42)
    R, C = 256, 512
    layer = torch.nn.Linear(C, R, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.uniform_(-0.1, 0.1)
    x = torch.empty(1, C, dtype=torch.bfloat16)
    with torch.no_grad():
        x.uniform_(-1.0, 1.0)
        # Inject real BF16 subnormal values into x[0, 0:4]
        x[0, 0] = torch.tensor(2.0 ** -133, dtype=torch.bfloat16)
        x[0, 1] = torch.tensor(3.0 * 2.0 ** -133, dtype=torch.bfloat16)
        x[0, 2] = torch.tensor(-2.0 ** -132, dtype=torch.bfloat16)
        x[0, 3] = torch.tensor(0.0, dtype=torch.bfloat16)

    # 1. Honest forward pass via hook
    handle, ver = attach_freivalds_hook(layer, trials=2, strict=True)
    y = layer(x)
    handle.remove()
    honest_rec = ver.receipts[-1]
    assert honest_rec["exact_fp_verified"] is True
    assert honest_rec["trials_passed"] == 2
    assert honest_rec["rounded_bf16_consistent"] is True
    print(
        f"[PyTorch Hook] {R}x{C} bf16 (torch {torch.__version__}): "
        f"honest={honest_rec['trials_passed']}/2 ({honest_rec['verify_ms']:.4f} ms), "
        f"commit={honest_rec['commitment_sha256'][:16]}..., "
        f"rounded_max_rel_err={honest_rec['rounded_max_rel_err']:.2e} PASS"
    )

    # 2. Tamper test A: flip 1 LSB in exact F_{2^61-1} witness y_m61[133]
    tampered_m61 = []
    # Recompute honest witness first, then corrupt row 133 by 1 LSB
    import ctypes
    from xeno_receipt_torch import tensor_bf16_to_u16_array
    w_arr, _ = tensor_bf16_to_u16_array(layer.weight)
    x_arr, _ = tensor_bf16_to_u16_array(x[0])
    for r in range(R):
        row_ptr = ctypes.cast(ctypes.byref(w_arr, r * C * 2), ctypes.POINTER(ctypes.c_uint16))
        tampered_m61.append(int(ver.lib.xj_bf16_dot_m61(row_ptr, x_arr, C)))
    tampered_m61[133] ^= 1
    tamper_rec = ver.verify_matvec(layer.weight, x[0], y_torch_bf16=y[0], y_m61_override=tampered_m61)
    assert tamper_rec["exact_fp_verified"] is False and tamper_rec["trials_passed"] == 0
    print(f"[Tamper A: y_m61 1-bit flip] caught={tamper_rec['trials_passed']}/2 passed -> CAUGHT PASS")

    # 3. Tamper test B: flip 1 bit in rounded BF16 PyTorch output y_torch[0, 17]
    y_bad = y[0].clone()
    y_bad_u16 = y_bad.view(torch.uint16)
    y_bad_u16[17] ^= 0x0100  # exponent LSB flip
    tamper_out_rec = ver.verify_matvec(layer.weight, x[0], y_torch_bf16=y_bad)
    assert tamper_out_rec["rounded_bf16_consistent"] is False
    print(f"[Tamper B: y_torch 1-bit flip] rounded_consistent={tamper_out_rec['rounded_bf16_consistent']} (rel_err={tamper_out_rec['rounded_max_rel_err']:.2e}) -> CAUGHT PASS")

    # 4. Triton honest runtime status
    triton_info = triton_status()
    assert triton_info["triton_runtime"] == "unverified_no_gpu" or triton_info["cuda_available"]
    print(f"[Triton Status] {triton_info['triton_runtime']}")

    payload = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "matrix_shape": [R, C],
        "honest_receipt": honest_rec,
        "tamper_m61_1bit_caught": (tamper_rec["trials_passed"] == 0),
        "tamper_m61_trials_passed": tamper_rec["trials_passed"],
        "tamper_bf16_output_caught": (tamper_out_rec["rounded_bf16_consistent"] is False),
        "tamper_bf16_rel_err": tamper_out_rec["rounded_max_rel_err"],
        "triton": triton_info,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[JSON] wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
