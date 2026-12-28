#!/usr/bin/env bash
set -e
root=/mnt/c/Users/Yuri/Documents/xeno-repos/xeno-algebraic-jewels
echo "=== 1. ASAN/UBSAN Tests (-Wall -Wextra -Werror) ==="
gcc -O2 -std=gnu11 -Wall -Wextra -Werror -fsanitize=address,undefined -I"$root/include" "$root/src/xeno_jewels.c" "$root/tests/test_all.c" -o /tmp/xj_test_all -lm
/tmp/xj_test_all
echo "=== 2. Release Benchmark (-O3 -march=native -Werror) ==="
gcc -O3 -march=native -std=gnu11 -Wall -Wextra -Werror -I"$root/include" "$root/src/xeno_jewels.c" "$root/bench/bench_suite.c" -o /tmp/xj_bench_suite -lm
/tmp/xj_bench_suite "$root/results/benchmarks.json" "$root/results/sample_receipt.json"
echo "=== 3. Validate JSON syntax ==="
python3 -c "import json; d=json.load(open('$root/results/benchmarks.json')); print('JSON OK, keys:', list(d.keys())); r=json.load(open('$root/results/sample_receipt.json')); print('Receipt OK:', r['schema'], 'trials:', r['trials_passed'])"
