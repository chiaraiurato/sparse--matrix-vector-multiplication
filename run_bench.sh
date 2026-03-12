#!/bin/sh
# run_bench.sh
# Runs the serial dense matmul benchmark for all required test cases:
#   - k values : 3, 6, 8, 20, 32  
#   - M/N ratios: M=N, M=3*N, N=2*M  

set -e

mkdir -p logs
BIN="./build/parallel-matrix-vector-multiplication"
LOG="logs/test.csv"

# Clear previous results
rm -f "$LOG"

# Base sizes
BASE_SIZES="500 1000 2000 4000"
K_VALUES="3 6 8 20 32"

echo "Running Dense Matrix-Multivector Multiplication benchmarks -> $LOG"

for BASE in $BASE_SIZES; do
    for K in $K_VALUES; do

        # Case 1: M = N (square)
        M=$BASE; N=$BASE
        echo "  [square]  M=$M N=$N k=$K"
        $BIN $M $N $K "$LOG"

        # Case 2: M = 3*N  (tall matrix)
        N=$BASE; M=$((3 * BASE))
        echo "  [M=3*N]   M=$M N=$N k=$K"
        $BIN $M $N $K "$LOG"

        # Case 3: N = 2*M  (wide matrix)
        M=$BASE; N=$((2 * BASE))
        echo "  [N=2*M]   M=$M N=$N k=$K"
        $BIN $M $N $K "$LOG"

    done
done

echo "Done. Results written to $LOG"