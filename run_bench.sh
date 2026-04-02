#!/bin/sh
# run_bench.sh
# Runs the serial dense matmul benchmark for all required test cases:
#   - k values : 3, 6, 8, 20, 32  
#   - M/N ratios: M=N, M=3*N, N=2*M  
# MODE=0 -> default transpose 
# MODE=1 -> texture memory
# MODE=2 -> MPI + OpenMP
# 

set -e

mkdir -p logs
#BIN="./build/parallel-matrix-vector-multiplication"
BIN="./build/main_mpi"
#LOG="logs/test_transpose_p4.csv"
NP=${NP:-4}
TIMEOUT=${TIMEOUT:-60}

run_mode(){
    local m="$1"
    case "$m" in 
        "0") log="plot/test_transpose_p${NP}.csv" ;;
        "1") log="plot/test_texture_p${NP}.csv" ;;
        "2") log="plot/test_mpi_openmp_p${NP}.csv" ;;
        *) echo "Invalid mode $m. Use 0 for transpose or 1 for texture memory." ; exit 1 ;;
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
        0) echo "MPI + CUDA (default/transpose)" ;;
        1) echo "MPI + CUDA (texture memory)"    ;;
        2) echo "MPI + OpenMP (CPU)"             ;;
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
        echo "    0 = MPI + CUDA default/transpose"
        echo "    1 = MPI + CUDA texture memory"
        echo "    2 = MPI + OpenMP (pure CPU)"
        exit 1
        ;;
esac