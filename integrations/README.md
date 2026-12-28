# Ecosystem Integrations (`SPEAR`, `VAEKTOR`, `XENO-KV`)

Three concrete, empirically verified bridges connecting `xeno-algebraic-jewels` to sibling MIT repositories (`superspear`, `VAEKTOR`, and `XENO-2765`, all MIT-licensed) — with external linking to avoid duplicating code and full honesty on negative regimes.

Run everything in WSL / Linux (with sibling checkouts at `/mnt/c/Users/Yuri/Documents/{superspear,VAEKTOR,XENO-2765}`):

```bash
bash integrations/run_all.sh
```

| Bridge | Source | JSON Receipt | Measured Verdict |
| :--- | :--- | :--- | :--- |
| **`SPEAR` × `xeno-jewels`** | [`spear_xeno/spear_xeno_bridge.c`](spear_xeno/spear_xeno_bridge.c) | [`../results/spear_xeno_bridge.json`](../results/spear_xeno_bridge.json) · [`../results/spear_gb10_verified_sample.json`](../results/spear_gb10_verified_sample.json) | **GO / Ready**: RBF certified filter prunes `31.33%` (`4M` scores, `0 FN`, `rel_dz=0`, `1.05×` — honestly flagged `NO-GO` by `eval-gb10-receipt.py` at `<1.05×` bar); `Kulisch92` recovers `1.5e-15` (`naive=0.0`, `err=0`); `Welford-Bucket` fixes `-9.4e8 → 0.500339`; `Freivalds BF16` `2/2` (`tamper=1`, `0.638 ms`, `≤ 2⁻¹²²`) validated live by `superspear/scripts/eval-gb10-receipt.py`. |
| **`VAEKTOR` × `SPEAR` × `xeno-jewels`** | [`se3_mitm/se3_mitm_demo.c`](se3_mitm/se3_mitm_demo.c) | [`../results/se3_mitm.json`](../results/se3_mitm.json) | **Strong Win**: `SPEAR` mono-pass `spear_se3_coeffs_fused_f32` hits **`17.99×`** vs `libm` (`err_d=1.06e-4`); optional external link to `VAEKTOR/release/vaektor.c` (compiled in isolation so its freestanding `math.h` never shadows glibc) matches to **`2.60e-15`** across 1,000 twists and **`2.000000000000000`** $\mathbb{Z}_2$ overlap at $\theta = \pi$; certified `SE(3)` MITM `512×512` (`262,144` poses) hits **`108.12×`** (`0.023 ms` vs `2.530 ms`, **`1/1,024` blk-pairs**, `exact=true`). |
| **`xeno-kv` × `GIGA-1B` (real NPZ)** | [`xeno_kv_giga/export_real_kv.py`](xeno_kv_giga/export_real_kv.py) · [`xeno_kv_giga/bench_xeno_kv_giga.c`](xeno_kv_giga/bench_xeno_kv_giga.c) | [`../results/xeno_kv_giga.json`](../results/xeno_kv_giga.json) | **Honest Negative at `T=2048`**: Exactness holds (`|Δln Z| = 1.24e-14..1.14e-13`, `DISK_SVD exact=true` on all 3 layers), **but** `4,096 keys / 64 buckets = 64 keys/bucket < 256 histogram bins`, so histogram softmax runs at **`0.77×–0.85×`** (`1.9×–2.4×` fewer `exp()`), and 1-byte global residual IVF degrades `ln Z` (`MAE=1.70..7.97` vs exact FP32 K). Use `GIGA-1B` only when bucket size `≫ 256` (e.g., `16,384` keys/bucket at multi-million-token scale) and keep lossless `BF16`/AR(2) for outlier-heavy Layer 0. |

## Additional Audit Note (`xeno-exact-numerics`)
- `xeno-exact-numerics/usecases/xeno_plusultra/plus_ultra1.c:145` uses `rng & MERSENNE61` instead of `rng % MERSENNE61` — a benign $1/2^{61}$ bias where residue `2^61-1` aliases `0` (NOT the `{0,1}` challenge bug caught in the Codex draft).
