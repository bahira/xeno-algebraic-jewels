# Standalone Flagship Apps (`apps/`)

Pure C99 applications built directly on `include/xeno_jewels.h` + `src/xeno_jewels.c` (`libc` + `libm` only, zero external deps):

| App | Purpose | Verified Receipt |
| :--- | :--- | :--- |
| [`xeno_receipt_cli.c`](xeno_receipt_cli.c) | Production-style `BF16` Freivalds compute-receipt CLI (`audit-demo`, `sign-bf16`, `verify-bf16`, exit `0`=VERIFIED / `2`=TAMPERED) | ASAN/UBSAN clean; `2/2` honest (`0.049 ms`), 1-bit tamper exit `2`; validated live by `superspear/scripts/eval-gb10-receipt.py` (`≤ 2⁻¹²²`) |
| [`xeno_markowitz_mmr.c`](xeno_markowitz_mmr.c) | Single zero-rebuild `DISK_SVD` index serving BOTH discrete Markowitz rank-8 optimization AND exact subspace-repelled diversity/MMR retrieval | Markowitz `8.05 ms` (`501` blks) vs `SEP_BALL` `24.65 ms` (`1,599` blks, `3.06×` faster, `exact=YES`); MMR-4 `exact=YES`, redundancy `0.1518` vs `0.2080` (`-27%`) |
| [`se3_mitm_4m.c`](se3_mitm_4m.c) | Exact `SE(3)` Lie-group MITM inverse-kinematics / pose-library retrieval over `2048×2048 = 4.19M` composed rigid poses modulo `q ~ −q` | **`157.03×`** (`0.271 ms` vs `42.48 ms` BF), **`1 / 16,384` blocks (`0.006%`)**, `exact=YES` |

Build any app:
```bash
gcc -O3 -march=native -std=gnu11 -Wall -Wextra -Werror -Iinclude src/xeno_jewels.c apps/<app>.c -lm -o <app>
```
