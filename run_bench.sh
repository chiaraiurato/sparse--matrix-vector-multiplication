#!/bin/sh
# run_bench.sh
# Runs the serial dense matmul benchmark for all required test cases:
#   - k values : 3, 6, 8, 20, 32  
#   - M/N ratios: M=N, M=3*N, N=2*M  

set -e

mkdir -p logs
#BIN="./build/parallel-matrix-vector-multiplication"
BIN="./build/main_mpi"
LOG="logs/test_transpose_p4.csv"
NP=4
TIMEOUT=60


# Clear previous results
rm -f "$LOG"

# Base sizes
BASE_SIZES="500 1000 2000 4000"
K_VALUES="3 6 8 20 32"

echo "Running Dense Matrix-Multivector Multiplication benchmarks with $NP process -> $LOG"

for BASE in $BASE_SIZES; do
    for K in $K_VALUES; do

        # Case 1: M = N (square)
        M=$BASE; N=$BASE
        echo "  [square]  M=$M N=$N k=$K"
        #$BIN $M $N $K "$LOG"
        timeout $TIMEOUT mpirun -np $NP $BIN $M $N $K "$LOG" || echo "  TIMEOUT/ERROR: M=$M N=$N k=$K"

        # Case 2: M = 3*N  (tall matrix)
        N=$BASE; M=$((3 * BASE))
        echo "  [M=3*N]   M=$M N=$N k=$K"
        #$BIN $M $N $K "$LOG"
        timeout $TIMEOUT mpirun -np $NP $BIN $M $N $K "$LOG" || echo "  TIMEOUT/ERROR: M=$M N=$N k=$K"


        # Case 3: N = 2*M  (wide matrix)
        M=$BASE; N=$((2 * BASE))
        echo "  [N=2*M]   M=$M N=$N k=$K"
        #$BIN $M $N $K "$LOG"
        timeout $TIMEOUT mpirun -np $NP $BIN $M $N $K "$LOG" || echo "  TIMEOUT/ERROR: M=$M N=$N k=$K"


    done
done

echo "Done. Results written to $LOG"