#!/usr/bin/env bash
set -e
root=/mnt/c/Users/Yuri/Documents/xeno-repos/xeno-algebraic-jewels
spear=/mnt/c/Users/Yuri/Documents/superspear
vaektor=/mnt/c/Users/Yuri/Documents/VAEKTOR/release
kvdir=/mnt/c/Users/Yuri/Documents/XENO-2765/real-kv-validation

echo "=== 1. SPEAR x xeno-jewels (RBF certified filter + Kulisch92 + Freivalds BF16 receipt) ==="
gcc -O3 -march=native -std=gnu11 -Wall -Wextra -Werror \
    -I"$root/include" -I"$spear/include/usecases" \
    "$root/src/xeno_jewels.c" "$root/integrations/spear_xeno/spear_xeno_bridge.c" \
    -o /tmp/xj_spear_bridge -lm
/tmp/xj_spear_bridge "$root/results/spear_xeno_bridge.json" "$root/results/spear_gb10_verified_sample.json"
python3 "$spear/scripts/eval-gb10-receipt.py" "$root/results/spear_gb10_verified_sample.json"

echo "=== 2a. SE(3) MITM (MIT-only + SPEAR fused) ==="
gcc -O3 -march=native -std=gnu11 -Wall -Wextra -Werror \
    -I"$root/include" -I"$spear/include/usecases" \
    "$root/src/xeno_jewels.c" "$root/integrations/se3_mitm/se3_mitm_demo.c" \
    -o /tmp/xj_se3_mit -lm
/tmp/xj_se3_mit "$root/results/se3_mitm_mit_only.json"

echo "=== 2b. SE(3) MITM (+ external VAEKTOR parity link, zero UNLICENSED code copied) ==="
# Compile vaektor.c in isolation so its freestanding math.h does not shadow glibc <math.h>
gcc -O3 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -c -I"$vaektor" "$vaektor/vaektor.c" -o /tmp/vaektor_ext.o
gcc -O3 -march=native -std=gnu11 -Wall -Wextra -Werror \
    -DUSE_VAEKTOR -include "$vaektor/vaektor.h" \
    -I"$root/include" -I"$spear/include/usecases" \
    "$root/src/xeno_jewels.c" "$root/integrations/se3_mitm/se3_mitm_demo.c" /tmp/vaektor_ext.o \
    -o /tmp/xj_se3_vaektor -lm
/tmp/xj_se3_vaektor "$root/results/se3_mitm.json"

echo "=== 3. xeno-kv x GIGA-1B on REAL transformer KV dumps (layers 0, 12, 23) ==="
python3 "$root/integrations/xeno_kv_giga/export_real_kv.py" "$kvdir" /tmp/real_kv_giga.bin
gcc -O3 -march=native -std=gnu11 -Wall -Wextra -Werror \
    -I"$root/include" \
    "$root/src/xeno_jewels.c" "$root/integrations/xeno_kv_giga/bench_xeno_kv_giga.c" \
    -o /tmp/xj_kv_giga -lm
/tmp/xj_kv_giga /tmp/real_kv_giga.bin "$root/results/xeno_kv_giga.json"

echo "=== 4. Verify all integration JSON files ==="
python3 -c "import json; [print('OK', p, list(json.load(open('$root/results/'+p)).keys())) for p in ['spear_xeno_bridge.json','spear_gb10_verified_sample.json','se3_mitm.json','xeno_kv_giga.json']]"
