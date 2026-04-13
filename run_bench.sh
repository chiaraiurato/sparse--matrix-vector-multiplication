#!/bin/sh
# run_bench.sh
# Runs the serial dense matmul benchmark for all required test cases:
#   - k values : 3, 6, 8, 20, 32  
#   - M/N ratios: M=N, M=3*N, N=2*M  
# MODE=0 -> row-wise kernel 
# MODE=1 -> tiled kernel
# MODE=2 -> transpode-tiled kernel 
# 

set -e

mkdir -p logs
BIN="./build/main_mpi"
NP=${NP:-4}
TIMEOUT=${TIMEOUT:-60}

run_mode(){
    local m="$1"
    case "$m" in 
        "0") log="plot/test_rowwise_p${NP}.csv" ;;
        "1") log="plot/test_p${NP}.csv" ;;
        "2") log="plot/test_tiled_p${NP}.csv" ;;
        *) echo "Invalid mode $m. Use 0 for row-wise, 1 for tiled, or 2 for transpose vector." ; exit 1 ;;
    esac
    echo "" 
    echo "----------------------------------------"
    echo "Mode $m | NP=$NP | log -> $log"
    echo "----------------------------------------"


# Clear previous results
rm -f "$log"

# Base sizes
BASE_SIZES="500 1000 2000 4000"
K_VALUES="3 6 8 20 32"

echo "Running Dense Matrix-Multivector Multiplication benchmarks with $NP process -> $log"

for BASE in $BASE_SIZES; do
    for K in $K_VALUES; do

        # Case 1: M = N (square)
        M=$BASE; N=$BASE
        echo "  [square]  M=$M N=$N k=$K mode=$m"
        #$BIN $M $N $K "$LOG"
        timeout $TIMEOUT mpirun -np $NP $BIN $M $N $K "$log" $m || echo "  TIMEOUT/ERROR: M=$M N=$N k=$K mode=$m"

        # Case 2: M = 3*N  (tall matrix)
        N=$BASE; M=$((3 * BASE))
        echo "  [M=3*N]   M=$M N=$N k=$K mode=$m"
        #$BIN $M $N $K "$LOG"
        timeout $TIMEOUT mpirun -np $NP $BIN $M $N $K "$log" $m || echo "  TIMEOUT/ERROR: M=$M N=$N k=$K mode=$m"


        # Case 3: N = 2*M  (wide matrix)
        M=$BASE; N=$((2 * BASE))
        echo "  [N=2*M]   M=$M N=$N k=$K mode=$m"
        #$BIN $M $N $K "$LOG"
        timeout $TIMEOUT mpirun -np $NP $BIN $M $N $K "$log" $m || echo "  TIMEOUT/ERROR: M=$M N=$N k=$K mode=$m"


    done
done

echo "Done. Results written to $log"
}

mode_label() {
    case "$1" in
        0) echo "MPI + CUDA (row-wise)" ;;
        1) echo "MPI + CUDA (tiled)"    ;;
        2) echo "MPI + CUDA (transpose vector)" ;;
        *) echo "unknown"                        ;;
    esac
}


case "$MODE" in
    0) run_mode 0 ;;
    1) run_mode 1 ;;
    2) run_mode 2 ;;
    *)
        echo "ERROR: invalid or missing MODE."
        echo "  Usage: MODE=<0|1|2> [NP=<n>] [TIMEOUT=<s>] $0"
        echo "    0 = MPI + CUDA row-wise kernel"
        echo "    1 = MPI + CUDA tiled kernel"
        echo "    2 = MPI + CUDA transpose vector kernel"
        exit 1
        ;;
esac