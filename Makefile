CC      ?= gcc
CFLAGS  ?= -O3 -march=native -std=gnu11 -Wall -Wextra -Werror
ASAN    ?= -O2 -std=gnu11 -Wall -Wextra -Werror -fsanitize=address,undefined
INC      = -Iinclude
LIBS     = -lm
SRC      = src/xeno_jewels.c

.PHONY: all test asan bench figs clean

all: test bench

test: tests/test_all.c $(SRC) include/xeno_jewels.h
	$(CC) $(CFLAGS) $(INC) $(SRC) tests/test_all.c -o build_test_all $(LIBS)
	./build_test_all

asan: tests/test_all.c $(SRC) include/xeno_jewels.h
	$(CC) $(ASAN) $(INC) $(SRC) tests/test_all.c -o build_test_asan $(LIBS)
	./build_test_asan

bench: bench/bench_suite.c $(SRC) include/xeno_jewels.h
	mkdir -p results
	$(CC) $(CFLAGS) $(INC) $(SRC) bench/bench_suite.c -o build_bench_suite $(LIBS)
	./build_bench_suite results/benchmarks.json results/sample_receipt.json

figs: results/benchmarks.json results/sample_receipt.json scripts/generate_figures.py
	python3 scripts/generate_figures.py

clean:
	rm -f build_test_all build_test_asan build_bench_suite *.exe
