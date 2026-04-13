#!/bin/sh
# run_bench.sh
# Runs the serial dense matmul benchmark for all required test cases:
#   - k values : 3, 6, 8, 20, 32  
#   - M/N ratios: M=N, M=3*N, N=2*M  
# MODE=0 -> naive
# MODE=1 -> optimized naive
# MODE=2 -> row-wise
# MODE=3 -> tiled
# MODE=4 -> transpose tiled
# MODE=5 -> texture memory



set -e

mkdir -p logs
BIN="./build/main_mpi"
NP=${NP:-4}
TIMEOUT=${TIMEOUT:-60}

run_mode(){
    local m="$1"
    case "$m" in 
        "0") log="plot/test_naive_p${NP}.csv" ;;
        "1") log="plot/test_optimized_naive_p${NP}.csv" ;;
        "2") log="plot/test_rowwise_p${NP}.csv" ;;
        "3") log="plot/test_tiled_p${NP}.csv" ;;
        "4") log="plot/test_transpose_p${NP}.csv" ;;
        "5") log="plot/test_texture_p${NP}.csv" ;;
        *) echo "Invalid mode $m. Use 0 for naive, 1 for optimized naive, 2 for row-wise, 3 for tiled, 4 for transpose tiled, or 5 for texture memory." ; exit 1 ;;
    esac
    echo "" 
    echo "----------------------------------------"
    echo "Mode $m | NP=$NP | log -> $log"
    echo "----------------------------------------"


# Clear previous results
rm -f "$log"

# Base sizes
BASE_SIZES="512 1024 2048 4096 8192"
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
        0) echo "MPI + CUDA (naive)" ;;
        1) echo "MPI + CUDA (optimized naive)" ;;
        2) echo "MPI + CUDA (row-wise)" ;;
        3) echo "MPI + CUDA (tiled)" ;;
        4) echo "MPI + CUDA (transpose tiled)" ;;
        5) echo "MPI + CUDA (texture memory)" ;;
        *) echo "unknown"                        ;;
    esac
}


case "$MODE" in
    0) run_mode 0 ;;
    1) run_mode 1 ;;
    2) run_mode 2 ;;
    3) run_mode 3 ;;
    4) run_mode 4 ;;
    5) run_mode 5 ;;
    *)
        echo "ERROR: invalid or missing MODE."
        echo "  Usage: MODE=<0|1|2> [NP=<n>] [TIMEOUT=<s>] $0"
        echo "    0 = MPI + CUDA row-wise kernel"
        echo "    1 = MPI + CUDA optimized naive kernel"
        echo "    2 = MPI + CUDA row-wise kernel"
        echo "    3 = MPI + CUDA tiled kernel"
        echo "    4 = MPI + CUDA transpose tiled kernel"
        echo "    5 = MPI + CUDA texture memory kernel"
        exit 1
        ;;
esac